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
 * \file test_aclnn_convolution_checker_cover.cpp
 * \brief aclnn_convolution.cpp 内部 checker / helper 白盒补测。
 *
 * 沿用 test_aclnn_convolution_internal_cover.cpp 的 direct-include 白盒模式：
 * 直接 include aclnn_convolution.cpp 以获得匿名命名空间内的 checker 与 helper，
 * 仅重命名该文件对外导出的强符号，避免与既有白盒 TU / 正式库抢符号。
 * 用例主要覆盖：参数校验 checkers 各错误分支、内部辅助函数、impl 分派与 execute 分支。
 */

#define OP_LOG_LIBOPAPI_ONLY

#include "opdev/op_log.h"

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

// 重命名 aclnn_convolution.cpp 中具有外部链接的强符号，避免与正式库 / 既有白盒 TU 冲突。
#define aclnnConvolutionGetWorkspaceSize conv_cover_aclnnConvolutionGetWorkspaceSize
#define aclnnConvTbcGetWorkspaceSize conv_cover_aclnnConvTbcGetWorkspaceSize
#define aclnnConvolution conv_cover_aclnnConvolution
#define aclnnConvTbc conv_cover_aclnnConvTbc
#define aclnnConvDepthwise2dGetWorkspaceSize conv_cover_aclnnConvDepthwise2dGetWorkspaceSize
#define aclnnConvDepthwise2d conv_cover_aclnnConvDepthwise2d
#define CreateConvolutionImpl conv_cover_CreateConvolutionImpl
#define CharToString conv_cover_CharToString

#include "../../../op_host/op_api/aclnn_convolution.cpp"

// 注意：不 undef 上述重命名宏。aclnn_convolution.cpp 内的 GET_FUNC_ID / REG_L0_FUNCTION
// 宏体在展开时仍会引用 CharToString；保持宏定义可使测试中复用 REG_L0_FUNCTION 时解析到
// 本 TU 内重命名后的实现。所有公共入口也统一走重命名符号，符合白盒 TU 隔离约定。

using namespace op;
using namespace std;

namespace {
using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
using ArrayPtr = std::unique_ptr<aclIntArray, void (*)(aclIntArray*)>;

TensorPtr T(const vector<int64_t>& shape, aclDataType dtype = ACL_FLOAT16, aclFormat format = ACL_FORMAT_NCHW)
{
    return TensorDesc(shape, dtype, format).ToAclType();
}

ArrayPtr A(const vector<int64_t>& values) { return IntArrayDesc(values).ToAclType(); }

TensorMeta MakeMeta(const vector<int64_t>& shape, aclDataType dtype = ACL_FLOAT16, aclFormat format = ACL_FORMAT_NCHW)
{
    auto tensor = T(shape, dtype, format);
    return TensorMeta(tensor.get());
}

FVector<int64_t> Vec(const vector<int64_t>& values)
{
    FVector<int64_t> v;
    for (auto x : values) {
        v.push_back(x);
    }
    return v;
}

// 构造一个 ConvEngine 的辅助对象，负责持有所有 aclTensor / aclIntArray 生命周期。
struct ConvSpec {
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
    uint64_t ws = 0;
    aclOpExecutor* execSlot = nullptr;
    aclOpExecutor** exec = nullptr;
    string entity = "ut_conv";
    std::unique_ptr<ConvEngine> engineCache;

    ConvSpec& In(const vector<int64_t>& s, aclDataType d = ACL_FLOAT16, aclFormat f = ACL_FORMAT_NCHW)
    {
        input = T(s, d, f);
        return *this;
    }
    ConvSpec& W(const vector<int64_t>& s, aclDataType d = ACL_FLOAT16, aclFormat f = ACL_FORMAT_NCHW)
    {
        weight = T(s, d, f);
        return *this;
    }
    ConvSpec& Out(const vector<int64_t>& s, aclDataType d = ACL_FLOAT16, aclFormat f = ACL_FORMAT_NCHW)
    {
        output = T(s, d, f);
        return *this;
    }
    ConvSpec& Bias(const vector<int64_t>& s, aclDataType d = ACL_FLOAT16, aclFormat f = ACL_FORMAT_ND)
    {
        bias = T(s, d, f);
        return *this;
    }
    ConvSpec& Stride(const vector<int64_t>& v)
    {
        stride = A(v);
        return *this;
    }
    ConvSpec& Pad(const vector<int64_t>& v)
    {
        padding = A(v);
        return *this;
    }
    ConvSpec& Dil(const vector<int64_t>& v)
    {
        dilation = A(v);
        return *this;
    }
    ConvSpec& OutPad(const vector<int64_t>& v)
    {
        outputPadding = A(v);
        return *this;
    }
    ConvSpec& Transposed(bool value)
    {
        transposed = value;
        return *this;
    }
    ConvSpec& Groups(int64_t value)
    {
        groups = value;
        return *this;
    }
    ConvSpec& Cube(int8_t value)
    {
        cubeMathType = value;
        return *this;
    }
    ConvSpec& Exec(aclOpExecutor* value)
    {
        execSlot = value;
        exec = &execSlot;
        return *this;
    }

    ConvParams Params()
    {
        return ConvParams{input.get(), weight.get(),        bias.get(), stride.get(), padding.get(), dilation.get(),
                          transposed,  outputPadding.get(), groups,     output.get(), cubeMathType,  &ws,
                          exec};
    }
    ConvEngine& Engine()
    {
        ConvParams p = Params();
        engineCache = std::make_unique<ConvEngine>(p);
        engineCache->entityName = entity;
        return *engineCache;
    }
};

ConvSpec Make2dSpec()
{
    ConvSpec s;
    s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
    return s;
}

// 供 ExecuteConvImpl 测试的假实现：可配置各阶段返回值。
class FakeConvImpl : public AclnnConvolution::ConvolutionImpl {
public:
    FakeConvImpl(aclnnStatus pre, aclnnStatus impl, aclnnStatus post, const aclTensor* in, const aclTensor* w,
                 const aclTensor* b, const aclIntArray* s, const aclIntArray* p, const aclIntArray* d,
                 const aclIntArray* op, aclTensor* out, aclOpExecutor* exec)
        : ConvolutionImpl(in, w, b, s, p, d, false, op, 1, out, false, 0, exec, "fake"),
          preRet(pre),
          implRet(impl),
          postRet(post)
    {}
    aclnnStatus PreProcess() override { return preRet; }
    aclnnStatus Impl() override { return implRet; }
    aclnnStatus PostProcess() override { return postRet; }

private:
    aclnnStatus preRet;
    aclnnStatus implRet;
    aclnnStatus postRet;
};
} // namespace

class conv_checker_cover_test : public testing::Test {
public:
    void SetUp() override {}
    void TearDown() override {}
};

/* ============================ 基础 helper ============================ */
TEST_F(conv_checker_cover_test, helpers_output_plane_dtype_pad)
{
    // IsOutputPlaneSizeOverLimit
    EXPECT_TRUE(IsOutputPlaneSizeOverLimit(4294967296ULL, 1, 1));
    EXPECT_FALSE(IsOutputPlaneSizeOverLimit(1, 0, 1));
    EXPECT_TRUE(IsOutputPlaneSizeOverLimit(50000000ULL, 100, 100));

    // GetUpperFloatDataType
    EXPECT_EQ(GetUpperFloatDataType(DataType::DT_DOUBLE, DataType::DT_FLOAT16), DataType::DT_DOUBLE);
    EXPECT_EQ(GetUpperFloatDataType(DataType::DT_FLOAT, DataType::DT_FLOAT16), DataType::DT_FLOAT);
    EXPECT_EQ(GetUpperFloatDataType(DataType::DT_BF16, DataType::DT_BF16), DataType::DT_BF16);
    EXPECT_EQ(GetUpperFloatDataType(DataType::DT_HIFLOAT8, DataType::DT_HIFLOAT8), DataType::DT_HIFLOAT8);
    EXPECT_EQ(GetUpperFloatDataType(DataType::DT_INT8, DataType::DT_INT8), DataType::DT_FLOAT);

    // Any / All 基础与递归终止分支
    EXPECT_FALSE(Any(1, Equal<int>));
    EXPECT_TRUE(All(1, Equal<int>));
    EXPECT_TRUE(Any(1, Equal<int>, 2, 1));
    EXPECT_FALSE(Any(1, Equal<int>, 2, 3));
    EXPECT_TRUE(All(1, Equal<int>, 1, 1));
    EXPECT_FALSE(All(1, Equal<int>, 1, 2));

    // ConstructPad 各分支
    {
        FVector<int64_t> oldPad{1, 2, 3};
        FVector<int64_t> shape{1, 2, 3};
        auto pad = ConstructPad(oldPad, shape);
        ASSERT_EQ(pad.size(), 1U);
        EXPECT_EQ(pad[0], 0);
    }
    {
        FVector<int64_t> oldPad{2};
        FVector<int64_t> shape{1, 2, 3};
        auto pad = ConstructPad(oldPad, shape);
        ASSERT_EQ(pad.size(), 1U);
        EXPECT_EQ(pad[0], 4);
    }
    {
        FVector<int64_t> oldPad{2};
        FVector<int64_t> shape{1, 2, 3, 4};
        auto pad = ConstructPad(oldPad, shape);
        ASSERT_EQ(pad.size(), 2U);
        EXPECT_EQ(pad[0], 0);
    }
    {
        FVector<int64_t> oldPad{1, 2, 3, 4};
        FVector<int64_t> shape{1, 2, 3, 4};
        auto pad = ConstructPad(oldPad, shape);
        ASSERT_EQ(pad.size(), 2U);
        EXPECT_EQ(pad[0], 3);
        EXPECT_EQ(pad[1], 7);
    }
    {
        FVector<int64_t> oldPad{1, 2, 3, 4};
        FVector<int64_t> shape{1, 2, 3, 4, 5};
        auto pad = ConstructPad(oldPad, shape);
        ASSERT_EQ(pad.size(), 4U);
        EXPECT_EQ(pad[0], 1);
    }
}

TEST_F(conv_checker_cover_test, l0_warper_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = T({1, 16, 8, 8});
    auto weight = T({16, 16, 3, 3});
    auto stride = A({1, 1});
    auto pad = A({0, 0});
    auto dilation = A({1, 1});
    ConvolutionOpInfo opInfo{};
    opInfo.inputDtype = DataType::DT_FLOAT16;
    opInfo.inputFormat = Format::FORMAT_NC1HWC0;
    opInfo.outputDtype = DataType::DT_FLOAT16;
    opInfo.outputFormat = Format::FORMAT_NC1HWC0;
    opInfo.weightDtype = DataType::DT_FLOAT16;
    opInfo.weightFormat = Format::FORMAT_FRACTAL_Z;
    opInfo.biasDtype = DataType::DT_FLOAT;
    opInfo.biasFormat = Format::FORMAT_ND;

    // 空 map -> 未匹配分支
    {
        std::map<std::string, L0FUNCTION> emptyMap;
        EXPECT_EQ(op::ConvL0Warper(emptyMap, opInfo, input.get(), weight.get(), nullptr, stride.get(), pad.get(),
                                   dilation.get(), false, nullptr, 1, false, executor.get()),
                  nullptr);
    }
    // FP16 非转置
    {
        std::map<std::string, L0FUNCTION> l0Functions;
        REG_L0_FUNCTION(l0Functions, Conv2d5HdFp16, DataType::DT_FLOAT16, Format::FORMAT_NC1HWC0, DataType::DT_FLOAT16,
                        Format::FORMAT_NC1HWC0);
        EXPECT_NE(op::ConvL0Warper(l0Functions, opInfo, input.get(), weight.get(), nullptr, stride.get(), pad.get(),
                                   dilation.get(), false, nullptr, 1, false, executor.get()),
                  nullptr);
    }
    // FP16 转置
    {
        std::map<std::string, L0FUNCTION> l0Functions;
        REG_L0_FUNCTION(l0Functions, ConvTranspose2d5HdFp16, DataType::DT_FLOAT16, Format::FORMAT_NC1HWC0,
                        DataType::DT_FLOAT16, Format::FORMAT_NC1HWC0);
        auto outPad = A({0, 0});
        EXPECT_NE(op::ConvL0Warper(l0Functions, opInfo, input.get(), weight.get(), nullptr, stride.get(), pad.get(),
                                   dilation.get(), true, outPad.get(), 1, false, executor.get()),
                  nullptr);
    }
    // FLOAT 非转置 / 转置走 WithFlag 分支
    {
        ConvolutionOpInfo floatInfo = opInfo;
        floatInfo.inputDtype = DataType::DT_FLOAT;
        floatInfo.outputDtype = DataType::DT_FLOAT;
        std::map<std::string, L0FUNCTION> l0Functions;
        REG_L0_FUNCTION(l0Functions, Conv2d5HdFp32, DataType::DT_FLOAT, Format::FORMAT_NC1HWC0, DataType::DT_FLOAT,
                        Format::FORMAT_NC1HWC0);
        EXPECT_NE(op::ConvL0Warper(l0Functions, floatInfo, input.get(), weight.get(), nullptr, stride.get(), pad.get(),
                                   dilation.get(), false, nullptr, 1, false, executor.get()),
                  nullptr);
        std::map<std::string, L0FUNCTION> l0TransposeFunctions;
        REG_L0_FUNCTION(l0TransposeFunctions, ConvTranspose2d5HdFp32, DataType::DT_FLOAT, Format::FORMAT_NC1HWC0,
                        DataType::DT_FLOAT, Format::FORMAT_NC1HWC0);
        auto outPad = A({0, 0});
        EXPECT_NE(op::ConvL0Warper(l0TransposeFunctions, floatInfo, input.get(), weight.get(), nullptr, stride.get(),
                                   pad.get(), dilation.get(), true, outPad.get(), 1, false, executor.get()),
                  nullptr);
    }
    // L0FuncWarperByOpType：未匹配 + regbase 命中
    {
        std::map<std::string, L0FUNCTION> emptyMap;
        EXPECT_EQ(
            op::L0FuncWarperByOpType(emptyMap, "Conv2DV2", input.get(), weight.get(), nullptr, DataType::DT_FLOAT16,
                                     stride.get(), pad.get(), dilation.get(), false, 1, false, executor.get()),
            nullptr);
        std::map<std::string, L0FUNCTION> l0Functions;
        REG_L0_FUNCTION_BY_OPTYPE(l0Functions, Conv2dV2NCHW, "Conv2DV2");
        NpuArchManager arch(NpuArch::DAV_3510);
        EXPECT_NE(
            op::L0FuncWarperByOpType(l0Functions, "Conv2DV2", input.get(), weight.get(), nullptr, DataType::DT_FLOAT16,
                                     stride.get(), pad.get(), dilation.get(), false, 1, false, executor.get()),
            nullptr);
    }
}

TEST_F(conv_checker_cover_test, conv_engine_infer_shape_branches)
{
    // 3D 非转置（走 3D padding 分支）
    {
        ConvSpec s;
        s.In({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Stride({1, 1, 1})
            .Pad({0, 0, 0})
            .Dil({1, 1, 1});
        auto engine = s.Engine();
        auto out = engine.CalcOutputShape();
        ASSERT_EQ(out.size(), 5U);
        EXPECT_EQ(out[2], 2);
    }
    // 1D 非转置（NCL）
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        auto engine = s.Engine();
        auto out = engine.CalcOutputShape();
        ASSERT_EQ(out.size(), 3U);
        EXPECT_EQ(out[2], 6);
    }
    // 2D 转置
    {
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true);
        auto engine = s.Engine();
        auto out = engine.CalcOutputShape();
        ASSERT_EQ(out.size(), 4U);
        EXPECT_EQ(out[1], 8);
        EXPECT_EQ(out[2], 10);
    }
    // 1D 转置（非 2D 分支）
    {
        ConvSpec s;
        s.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 10}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Transposed(true);
        auto engine = s.Engine();
        auto out = engine.CalcOutputShape();
        ASSERT_EQ(out.size(), 3U);
        EXPECT_EQ(out[1], 8);
    }
    // ChannelLast（NHWC）输出 C 追加在末尾
    {
        ConvSpec s;
        s.In({1, 8, 8, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .W({4, 3, 3, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .Out({1, 6, 6, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .Stride({1, 1})
            .Pad({0, 0, 0, 0})
            .Dil({1, 1});
        auto engine = s.Engine();
        auto out = engine.CalcOutputShape();
        ASSERT_EQ(out.size(), 4U);
        EXPECT_EQ(out[1], 6);
        EXPECT_EQ(out[3], 4);
    }
}

/* ============================ Dim / Tbc / Depthwise dim checkers ============================ */
TEST_F(conv_checker_cover_test, dim_checker_branches)
{
    DimChecker checker;

    // 输入维度非法
    {
        ConvSpec s;
        s.In({2, 3}).W({2, 3}).Out({2, 3});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // weight 维度非法
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4}).Out({1, 4, 8, 8});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // output 维度非法
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // weightDim != inputDim
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3, 3}).Out({1, 4, 8, 8});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // outputDim != inputDim
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 8, 8, 1});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 合法（bias 为空）
    {
        auto s = Make2dSpec();
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_SUCCESS);
    }
    // bias 维度非法
    {
        auto s = Make2dSpec();
        s.Bias({2, 4});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 转置 bias 长度不匹配
    {
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true)
            .Bias({5});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 非转置 bias 长度不匹配
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({8, 4, 3, 3}).Out({1, 8, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1}).Bias({5});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // stride 长度不匹配
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 6, 6}).Stride({1}).Pad({0, 0}).Dil({1, 1});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // dilation 长度不匹配
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 4D 非转置 padding 长度非法
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0, 0}).Dil({1, 1});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 5D 非转置 padding 长度非法
    {
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Stride({1, 1, 1})
            .Pad({0, 0})
            .Dil({1, 1, 1});
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 转置 outputPadding 长度非法
    {
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0})
            .Transposed(true);
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 4D 转置 padding 允许 4 维
    {
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0, 0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true);
        auto e = s.Engine();
        EXPECT_EQ(checker.Check(e), ACLNN_SUCCESS);
    }
}

TEST_F(conv_checker_cover_test, check_tbc_dim_branches)
{
    auto self = T({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
    auto weight = T({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
    auto bias = T({16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto output = T({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
    EXPECT_EQ(CheckTbcDim("ut", self.get(), weight.get(), bias.get(), output.get()), ACLNN_SUCCESS);

    auto badSelf = T({2, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
    EXPECT_EQ(CheckTbcDim("ut", badSelf.get(), weight.get(), bias.get(), output.get()), ACLNN_ERR_PARAM_INVALID);
    auto badWeight = T({16, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
    EXPECT_EQ(CheckTbcDim("ut", self.get(), badWeight.get(), bias.get(), output.get()), ACLNN_ERR_PARAM_INVALID);
    auto badOutput = T({2, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
    EXPECT_EQ(CheckTbcDim("ut", self.get(), weight.get(), bias.get(), badOutput.get()), ACLNN_ERR_PARAM_INVALID);
    auto badBias = T({2, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ(CheckTbcDim("ut", self.get(), weight.get(), badBias.get(), output.get()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(conv_checker_cover_test, dim_checker_depthwise2d_branches)
{
    DimCheckerDepthwise2d checker;
    auto base = []() {
        ConvSpec s;
        s.In({1, 16, 8, 8}).W({16, 1, 3, 3}).Out({1, 16, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        return s;
    };
    {
        auto s = base();
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        auto s = base();
        s.In({1, 16, 8});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = base();
        s.W({16, 1, 3});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = base();
        s.Out({1, 16, 6});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = base();
        s.Bias({2, 16});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = base();
        s.Stride({1});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = base();
        s.Dil({1});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = base();
        s.Pad({0});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
}

/* ============================ Dtype checkers ============================ */
TEST_F(conv_checker_cover_test, dtype_checker_branches)
{
    // 正常
    {
        auto s = Make2dSpec();
        EXPECT_EQ(DtypeChecker().Check(s.Engine()), ACLNN_SUCCESS);
    }
    // bias dtype 不支持
    {
        auto s = Make2dSpec();
        s.Bias({4}, ACL_INT8);
        EXPECT_EQ(DtypeChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // input dtype 不支持
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}, ACL_INT8)
            .W({4, 4, 3, 3}, ACL_INT8)
            .Out({1, 4, 6, 6}, ACL_INT8)
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1});
        EXPECT_EQ(DtypeChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // weight dtype 不支持
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}, ACL_FLOAT16)
            .W({4, 4, 3, 3}, ACL_INT8)
            .Out({1, 4, 6, 6}, ACL_FLOAT16)
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1});
        EXPECT_EQ(DtypeChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // output dtype 不支持
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}, ACL_FLOAT16)
            .W({4, 4, 3, 3}, ACL_FLOAT16)
            .Out({1, 4, 6, 6}, ACL_INT8)
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1});
        EXPECT_EQ(DtypeChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, dtype_checker_tbc_branches)
{
    auto make = [](aclDataType inDtype, aclDataType wDtype, aclDataType outDtype, aclDataType biasDtype,
                   bool withBias) {
        ConvSpec s;
        s.In({2, 16, 8}, inDtype, ACL_FORMAT_NCL)
            .W({16, 16, 3}, wDtype, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, outDtype, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        if (withBias) {
            s.Bias({16}, biasDtype);
        }
        return s;
    };
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, true);
        EXPECT_EQ(DtypeCheckerTbc().Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, ACL_INT8, true);
        EXPECT_EQ(DtypeCheckerTbc().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = make(ACL_INT8, ACL_INT8, ACL_INT8, ACL_FLOAT16, false);
        EXPECT_EQ(DtypeCheckerTbc().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT, ACL_FLOAT16, ACL_FLOAT16, false);
        EXPECT_EQ(DtypeCheckerTbc().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT, ACL_FLOAT16, false);
        EXPECT_EQ(DtypeCheckerTbc().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, dtype_checker_depthwise2d_branches)
{
    auto make = [](aclDataType inDtype, aclDataType wDtype, aclDataType outDtype, aclDataType biasDtype,
                   bool withBias) {
        ConvSpec s;
        s.In({1, 16, 8, 8}, inDtype)
            .W({16, 1, 3, 3}, wDtype)
            .Out({1, 16, 6, 6}, outDtype)
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1});
        if (withBias) {
            s.Bias({16}, biasDtype);
        }
        return s;
    };
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, true);
        EXPECT_EQ(DtypeCheckerDepthwise2d().Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, ACL_INT8, true);
        EXPECT_EQ(DtypeCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = make(ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT, true);
        EXPECT_EQ(DtypeCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto s = make(ACL_INT8, ACL_INT8, ACL_INT8, ACL_FLOAT16, false);
        EXPECT_EQ(DtypeCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, nullptr_checker_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    {
        auto s = Make2dSpec();
        s.Exec(executor.get());
        EXPECT_EQ(NullptrChecker().Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true)
            .Exec(executor.get());
        EXPECT_EQ(NullptrChecker().Check(s.Engine()), ACLNN_SUCCESS);
    }
}

/* ============================ Format checkers ============================ */
TEST_F(conv_checker_cover_test, format_checker_branches)
{
    FormatChecker checker;
    // 1D 全部 NCL -> 成功；weight 非 NCL -> 失败
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // input/output format 不一致
    {
        auto s = Make2dSpec();
        s.Out({1, 4, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // bias format 不在允许集合（NHWC）
    {
        auto s = Make2dSpec();
        s.Bias({4}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 2D 非转置：非 regbase 下 weight FRACTAL_Z 允许
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.W({4, 4, 3, 3}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_Z);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_SUCCESS);
    }
    // 2D 非转置：非 regbase 下 weight NHWC 拒绝
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.W({4, 4, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 2D 非转置：regbase 下 weight FRACTAL_Z 拒绝
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = Make2dSpec();
        s.W({4, 4, 3, 3}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_Z);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 2D 非转置：input 非 NCHW
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.In({1, 8, 8, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC).Out({1, 6, 6, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 2D 非转置：直接调 CheckConv2d 覆盖 output 非 NCHW 分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.Out({1, 4, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        auto e = s.Engine();
        EXPECT_EQ(checker.CheckConv2d(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 2D 转置：input/weight/output 非 NCHW 分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 8, 8, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .W({4, 8, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Out({1, 8, 10, 10}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Transposed(true);
        EXPECT_EQ(checker.CheckConv2d(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).Out({1, 8, 10, 10}).Transposed(true);
        EXPECT_EQ(checker.CheckConv2d(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}, ACL_FLOAT16, ACL_FORMAT_NHWC).Transposed(true);
        EXPECT_EQ(checker.CheckConv2d(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 2D 转置：合法
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_SUCCESS);
    }
    // 3D 非 regbase：input/weight/output 非法与合法
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 3D 非 regbase：直接 CheckConv3d 覆盖 output 非法（非 NCDHW/NDHWC）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_EQ(checker.CheckConv3d(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 3D regbase：weight/input 非 NCDHW 拒绝
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NDHWC)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NDHWC)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 3D regbase：直接 CheckConv3d 覆盖 output 非 NCDHW
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
        EXPECT_EQ(checker.CheckConv3d(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // 3D regbase：合法
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_SUCCESS);
    }
    // 非法维度（2D 输入）走 default 分支
    {
        ConvSpec s;
        s.In({2, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .W({2, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Out({2, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_EQ(checker.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, format_checker_tbc_and_depthwise_branches)
{
    FormatCheckerTbc tbc;
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(tbc.Check(s.Engine()), ACLNN_SUCCESS);
    }
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(tbc.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(tbc.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_EQ(tbc.Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }

    FormatCheckerDepthwise2d dw;
    auto make = [](aclFormat inFmt, aclFormat wFmt, aclFormat outFmt) {
        ConvSpec s;
        s.In({1, 16, 8, 8}, ACL_FLOAT16, inFmt)
            .W({16, 1, 3, 3}, ACL_FLOAT16, wFmt)
            .Out({1, 16, 6, 6}, ACL_FLOAT16, outFmt);
        return s;
    };
    EXPECT_EQ(dw.Check(make(ACL_FORMAT_NCHW, ACL_FORMAT_NCHW, ACL_FORMAT_NCHW).Engine()), ACLNN_SUCCESS);
    EXPECT_EQ(dw.Check(make(ACL_FORMAT_NHWC, ACL_FORMAT_NCHW, ACL_FORMAT_NCHW).Engine()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(dw.Check(make(ACL_FORMAT_NCHW, ACL_FORMAT_NHWC, ACL_FORMAT_NCHW).Engine()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(dw.Check(make(ACL_FORMAT_NCHW, ACL_FORMAT_NCHW, ACL_FORMAT_NHWC).Engine()), ACLNN_ERR_PARAM_INVALID);
}

/* ============================ ValueChecker ============================ */
TEST_F(conv_checker_cover_test, value_checker_check_paths)
{
    // 全部合法
    {
        auto s = Make2dSpec();
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_SUCCESS);
    }
    // CheckShape 失败
    {
        auto s = Make2dSpec();
        auto e = s.Engine();
        e.meta.input.n_ = -1;
        EXPECT_EQ(ValueChecker().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // stride 非正
    {
        auto s = Make2dSpec();
        s.Stride({0, 1});
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // dilation 非正
    {
        auto s = Make2dSpec();
        s.Dil({1, 0});
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckPad 失败：kernel 大于输入
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 9, 9}).Out({1, 4, 1, 1}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // groups <= 0
    {
        auto s = Make2dSpec();
        s.Groups(0);
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckChannelAndGroups 失败（weight C * groups != input C）
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1}).Groups(2);
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckConvBias 失败
    {
        auto s = Make2dSpec();
        s.Bias({5});
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckEmptyTensor 失败（transposed && input.C == 0）
    {
        ConvSpec s;
        s.In({1, 0, 8, 8})
            .W({0, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true);
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckEmptyTensorTransposed 失败（regbase + input 空间维为 0）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 0, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true);
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // padBinaryValid 失败（非 regbase + transposed + 空洞过大）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 7, 7})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({200, 200})
            .OutPad({0, 0})
            .Transposed(true);
        EXPECT_EQ(ValueChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, value_checker_helper_branches)
{
    // CheckVectorValueGt0 错误与成功
    {
        FVector<int64_t> bad{1, 0};
        EXPECT_EQ(ValueChecker::CheckVectorValueGt0("ut", "strides", bad), ACLNN_ERR_PARAM_INVALID);
        FVector<int64_t> good{1, 2};
        EXPECT_EQ(ValueChecker::CheckVectorValueGt0("ut", "strides", good), ACLNN_SUCCESS);
    }
    // CheckPad：2D/3D/转置/空 tensor
    {
        auto inMeta = MakeMeta({1, 4, 8, 8});
        auto wMeta = MakeMeta({4, 4, 3, 3});
        FVector<int64_t> dilation{1, 1};
        FVector<int64_t> padding{0, 0};
        EXPECT_EQ(ValueChecker::CheckPad("ut", inMeta, wMeta, dilation, padding, false), ACLNN_SUCCESS);
        auto wBig = MakeMeta({4, 4, 9, 9});
        EXPECT_EQ(ValueChecker::CheckPad("ut", inMeta, wBig, dilation, padding, false), ACLNN_ERR_PARAM_INVALID);
        auto in3d = MakeMeta({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w3d = MakeMeta({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        FVector<int64_t> dilation3{1, 1, 1};
        FVector<int64_t> padding3{0, 0, 0};
        EXPECT_EQ(ValueChecker::CheckPad("ut", in3d, w3d, dilation3, padding3, false), ACLNN_SUCCESS);
        // transposed 跳过 pad 计算
        auto wBig3d = MakeMeta({4, 4, 30, 30, 30}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(ValueChecker::CheckPad("ut", in3d, wBig3d, dilation3, padding3, true), ACLNN_SUCCESS);
    }
    // CheckConvBias：1D 长度不匹配 / 2D 非法 / 2D 合法
    {
        auto biasMeta = MakeMeta({3}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto inMeta = MakeMeta({1, 4, 8, 8});
        EXPECT_EQ(ValueChecker::CheckConvBias("ut", biasMeta, inMeta, 5), ACLNN_ERR_PARAM_INVALID);
        auto bias2d = MakeMeta({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_EQ(ValueChecker::CheckConvBias("ut", bias2d, inMeta, 3), ACLNN_ERR_PARAM_INVALID);
        auto bias2dOk = MakeMeta({1, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_EQ(ValueChecker::CheckConvBias("ut", bias2dOk, inMeta, 3), ACLNN_SUCCESS);
        auto bias2dBadC = MakeMeta({1, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_EQ(ValueChecker::CheckConvBias("ut", bias2dBadC, inMeta, 3), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckChannelAndGroups：非转置 weight.N % groups != 0；成功
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({5, 2, 3, 3}).Out({1, 5, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1}).Groups(2);
        auto e = s.Engine();
        int64_t outChannel = -1;
        EXPECT_EQ(ValueChecker::CheckChannelAndGroups(e, outChannel), ACLNN_ERR_PARAM_INVALID);

        ConvSpec s2;
        s2.In({1, 4, 8, 8}).W({8, 4, 3, 3}).Out({1, 8, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        auto e2 = s2.Engine();
        EXPECT_EQ(ValueChecker::CheckChannelAndGroups(e2, outChannel), ACLNN_SUCCESS);
        EXPECT_EQ(outChannel, 8);
    }
    // CheckShape：CheckShapeByDim 失败 / input 空间维为负 / 权重空间维为 0 / regbase+transposed 空 weight continue /
    // 成功
    {
        auto inMeta = MakeMeta({1, 4, 8, 8});
        auto wMeta = MakeMeta({4, 4, 3, 3});
        EXPECT_EQ(ValueChecker::CheckShape("ut", inMeta, wMeta, false), ACLNN_SUCCESS);

        auto badMeta = MakeMeta({1, 4, 8, 8});
        badMeta.n_ = -1;
        EXPECT_EQ(ValueChecker::CheckShape("ut", badMeta, wMeta, false), ACLNN_ERR_PARAM_INVALID);

        auto negMeta = MakeMeta({1, 4, 8, 8});
        negMeta.shape[2] = -1;
        EXPECT_EQ(ValueChecker::CheckShape("ut", negMeta, wMeta, false), ACLNN_ERR_PARAM_INVALID);

        auto zeroW = MakeMeta({4, 4, 0, 0});
        EXPECT_EQ(ValueChecker::CheckShape("ut", inMeta, zeroW, false), ACLNN_ERR_PARAM_INVALID);

        NpuArchManager arch(NpuArch::DAV_3510);
        auto zeroWMeta = MakeMeta({4, 4, 0, 0});
        zeroWMeta.isZeroTensor_ = true;
        EXPECT_EQ(ValueChecker::CheckShape("ut", inMeta, zeroWMeta, true), ACLNN_SUCCESS);
    }
}

TEST_F(conv_checker_cover_test, value_checker_transposed_and_padbinary_helpers)
{
    // CheckTransposedFormat：非 regbase 直接成功
    {
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({4, 8, 3, 3})
            .Out({1, 8, 10, 10})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true);
        auto e = s.Engine();
        EXPECT_EQ(ValueChecker::CheckTransposedFormat(e), ACLNN_SUCCESS);
    }
    // CheckTransposedFormat：regbase 下 input/weight/output 非法与成功
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .W({4, 8, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Out({1, 8, 10, 10}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .Transposed(true);
        EXPECT_EQ(ValueChecker::CheckTransposedFormat(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).Out({1, 8, 10, 10}).Transposed(true);
        EXPECT_EQ(ValueChecker::CheckTransposedFormat(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}, ACL_FLOAT16, ACL_FORMAT_NHWC).Transposed(true);
        EXPECT_EQ(ValueChecker::CheckTransposedFormat(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        EXPECT_EQ(ValueChecker::CheckTransposedFormat(s.Engine()), ACLNN_SUCCESS);
    }
    // CheckEmptyTensorTransposed：非 regbase 成功
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(s.Engine()), ACLNN_SUCCESS);
    }
    // CheckEmptyTensorTransposed：regbase 各错误分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        auto e = s.Engine();
        e.meta.input.format = Format::FORMAT_NHWC;
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(e), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        auto e = s.Engine();
        e.meta.weight.shape[0] = 0;
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(e), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        auto e = s.Engine();
        e.meta.input.shape[2] = 0;
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(e), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        auto e = s.Engine();
        e.meta.weight.shape[2] = -1;
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(e), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        auto e = s.Engine();
        e.meta.weight.shape[2] = 0;
        e.meta.output.shape[2] = 2;
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(e), ACLNN_ERR_PARAM_INVALID);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        auto e = s.Engine();
        e.meta.input.isZeroTensor_ = true;
        EXPECT_EQ(ValueChecker::CheckEmptyTensorTransposed(e), ACLNN_SUCCESS);
    }
    // GetPadBinaryValidFlag：1D/2D/3D 权重与 pad 合法/非法
    {
        auto e1 = Make2dSpec().Engine();
        e1.meta.weight = MakeMeta({4, 4, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        e1.meta.dilation = Vec({1});
        e1.meta.padding = Vec({0});
        std::stringstream ss;
        EXPECT_TRUE(ValueChecker::GetPadBinaryValidFlag(e1, ss));
    }
    {
        auto e4 = Make2dSpec().Engine();
        e4.meta.weight = MakeMeta({4, 4, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        e4.meta.dilation = Vec({1, 1});
        e4.meta.padding = Vec({0, 0, 0, 0});
        std::stringstream ss;
        EXPECT_TRUE(ValueChecker::GetPadBinaryValidFlag(e4, ss));
    }
    {
        auto e5 = Make2dSpec().Engine();
        e5.meta.weight = MakeMeta({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        e5.meta.dilation = Vec({1, 1, 1});
        e5.meta.padding = Vec({0, 0, 0});
        std::stringstream ss;
        EXPECT_TRUE(ValueChecker::GetPadBinaryValidFlag(e5, ss));
        e5.meta.dilation = Vec({200, 200, 200});
        std::stringstream ss2;
        EXPECT_FALSE(ValueChecker::GetPadBinaryValidFlag(e5, ss2));
    }
    // padBinaryValid：非转置直接 true；转置空 tensor 直接 true；转置合法 true
    {
        auto e = Make2dSpec().Engine();
        EXPECT_TRUE(ValueChecker::padBinaryValid(e));
    }
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1}).Transposed(true);
        auto e = s.Engine();
        e.meta.input.isZeroTensor_ = true;
        EXPECT_TRUE(ValueChecker::padBinaryValid(e));
    }
    {
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({4, 4, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1}).Transposed(true);
        auto e = s.Engine();
        e.meta.weight.shape = Vec({4, 4, 3, 3});
        e.meta.dilation = Vec({1, 1});
        e.meta.padding = Vec({0, 0, 0, 0});
        EXPECT_TRUE(ValueChecker::padBinaryValid(e));
    }
}

/* ============================ Tbc / Depthwise ValueChecker ============================ */
TEST_F(conv_checker_cover_test, value_checker_tbc_branches)
{
    auto make = []() {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .Bias({16});
        return s;
    };
    {
        auto s = make();
        EXPECT_EQ(ValueCheckerTbc().Check(s.Engine()), ACLNN_SUCCESS);
    }
    // CheckShapeTbc 失败
    {
        auto s = make();
        auto e = s.Engine();
        e.meta.input.n_ = -1;
        EXPECT_EQ(ValueCheckerTbc().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckConvBiasTbc 失败
    {
        auto s = make();
        s.Bias({5});
        EXPECT_EQ(ValueCheckerTbc().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // kernelSize <= 0
    {
        auto s = make();
        s.W({16, 16, 0}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto e = s.Engine();
        EXPECT_EQ(ValueCheckerTbc().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckPadTbc 失败
    {
        auto s = make();
        s.W({16, 16, 11}, ACL_FLOAT16, ACL_FORMAT_NCL).Out({2, 16, 1}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto e = s.Engine();
        EXPECT_EQ(ValueCheckerTbc().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // weight C != input C
    {
        auto s = make();
        s.W({16, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto e = s.Engine();
        EXPECT_EQ(ValueCheckerTbc().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckShapeTbc 直接调用：权重负值
    {
        auto inMeta = MakeMeta({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto wMeta = MakeMeta({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto outMeta = MakeMeta({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        wMeta.c_ = -1;
        ValueCheckerTbc tbc;
        EXPECT_EQ(tbc.CheckShapeTbc("ut", inMeta, wMeta, outMeta), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, value_checker_depthwise2d_branches)
{
    auto make = []() {
        ConvSpec s;
        s.In({1, 16, 8, 8}).W({16, 1, 3, 3}).Out({1, 16, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1}).Bias({16});
        return s;
    };
    {
        auto s = make();
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(s.Engine()), ACLNN_SUCCESS);
    }
    // CheckShapeDepthwise2d 失败
    {
        auto s = make();
        auto e = s.Engine();
        e.meta.input.n_ = -1;
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // stride 非正
    {
        auto s = make();
        s.Stride({0, 1});
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // dilation 非正
    {
        auto s = make();
        s.Dil({1, 0});
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckPadDepthwise2d 失败
    {
        auto s = make();
        s.W({16, 1, 9, 9});
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // weight.C 既非 0 也非 1
    {
        auto s = make();
        s.W({16, 2, 3, 3});
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // bias 与 outChannel 不匹配
    {
        auto s = make();
        s.Bias({5});
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckShapeDepthwise2d 空间维为负
    {
        auto s = make();
        auto e = s.Engine();
        e.meta.input.shape[2] = -1;
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 权重空间维 <= 0
    {
        auto s = make();
        auto e = s.Engine();
        e.meta.weight.shape[2] = 0;
        EXPECT_EQ(ValueCheckerDepthwise2d().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
}

/* ============================ ConvXd / Hardware / TempSWLimit ============================ */
TEST_F(conv_checker_cover_test, convxd_checker_branches)
{
    // ConvXdCheckerTbc：不匹配 + 匹配
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 5}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        EXPECT_EQ(ConvXdCheckerTbc().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        EXPECT_EQ(ConvXdCheckerTbc().Check(s.Engine()), ACLNN_SUCCESS);
    }
    // ConvXdChecker：不匹配
    {
        auto s = Make2dSpec();
        s.Out({1, 4, 5, 5});
        EXPECT_EQ(ConvXdChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // ConvXdChecker：regbase 下 output plane 检查（4D / 5D）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = Make2dSpec();
        EXPECT_EQ(ConvXdChecker().Check(s.Engine()), ACLNN_SUCCESS);
        ConvSpec s5;
        s5.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Stride({1, 1, 1})
            .Pad({0, 0, 0})
            .Dil({1, 1, 1});
        EXPECT_EQ(ConvXdChecker().Check(s5.Engine()), ACLNN_SUCCESS);
    }
    // ConvXdChecker：regbase 下 output plane 超限（4D）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 100000, 100000}).W({4, 4, 1, 1}).Out({1, 4, 100000, 100000}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        EXPECT_EQ(ConvXdChecker().Check(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // ConvXdChecker：空 tensor 且 output 非空 -> 报错
    {
        // input/weight 的 C 维为 0（空 tensor），但空间维仍可推断出 {1,4,6,6}，output 非空
        ConvSpec s;
        s.In({1, 0, 8, 8}).W({4, 0, 3, 3}).Out({1, 4, 6, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        auto e = s.Engine();
        EXPECT_EQ(ConvXdChecker().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // ConvXdChecker：空 tensor 且 output 也空，但推断出负维度
    {
        ConvSpec s;
        s.In({1, 4, 0, 8}).W({4, 4, 3, 3}).Out({1, 4, 0, 6}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        auto e = s.Engine();
        e.meta.input.isZeroTensor_ = true;
        e.meta.output.isZeroTensor_ = true;
        e.meta.output.shape = Vec({1, 4, -2, 6});
        EXPECT_EQ(ConvXdChecker().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, hardware_and_temp_sw_limit_checkers)
{
    // CheckConvCubeMathType：合法与非法
    EXPECT_EQ(CheckConvCubeMathType("ut", 0, DataType::DT_FLOAT16), ACLNN_SUCCESS);
    EXPECT_EQ(CheckConvCubeMathType("ut", 9, DataType::DT_FLOAT16), ACLNN_ERR_PARAM_INVALID);
    // 非合法 cubeMathType 组合：USE_HF32 + FP16 可能非法，由 CheckCubeMathType 决定，不强制断言值
    (void)CheckConvCubeMathType("ut", 3, DataType::DT_FLOAT16);

    auto s = Make2dSpec();
    auto e = s.Engine();
    // 默认 910B：HardwareLimitChecker 与 TempSWLimit 成功
    EXPECT_EQ(HardwareLimitChecker().Check(e), ACLNN_SUCCESS);
    EXPECT_EQ(TemporarySoftwareLimitChecker().Check(e), ACLNN_SUCCESS);
    EXPECT_EQ(TemporarySoftwareLimitCheckerTbc().Check(e), ACLNN_SUCCESS);

    // 非 regbase 下各 NpuArch 分支
    {
        NpuArchManager arch(NpuArch::DAV_1001);
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(e), ACLNN_SUCCESS);
        EXPECT_EQ(TemporarySoftwareLimitCheckerTbc().Check(e), ACLNN_SUCCESS);
    }
    {
        NpuArchManager arch(NpuArch::DAV_2002);
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(e), ACLNN_SUCCESS);
        EXPECT_EQ(TemporarySoftwareLimitCheckerTbc().Check(e), ACLNN_SUCCESS);
    }
    // DAV_3002：4D 非转置成功；3D 或转置失败
    {
        NpuArchManager arch(NpuArch::DAV_3002);
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(e), ACLNN_SUCCESS);
        ConvSpec s5;
        s5.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(s5.Engine()), ACLNN_ERR_PARAM_INVALID);
        ConvSpec sT;
        sT.In({1, 4, 8, 8}).W({4, 8, 3, 3}).Out({1, 8, 10, 10}).Transposed(true);
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(sT.Engine()), ACLNN_ERR_PARAM_INVALID);
        // Tbc 检查器对 DAV_3002 走 default 分支
        EXPECT_EQ(TemporarySoftwareLimitCheckerTbc().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // 未知 NpuArch -> default 分支
    {
        NpuArchManager arch(static_cast<NpuArch>(3102));
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(e), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(TemporarySoftwareLimitCheckerTbc().Check(e), ACLNN_ERR_PARAM_INVALID);
    }
    // regbase 直接成功
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        EXPECT_EQ(TemporarySoftwareLimitChecker().Check(e), ACLNN_SUCCESS);
        EXPECT_EQ(TemporarySoftwareLimitCheckerTbc().Check(e), ACLNN_SUCCESS);
    }
}

/* ============================ 组合 check / bias 辅助 ============================ */
TEST_F(conv_checker_cover_test, conv_params_check_and_bias_helpers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // CheckConvParams 合法 / 非法
    {
        auto s = Make2dSpec();
        s.Exec(executor.get());
        EXPECT_EQ(CheckConvParams(s.Engine()), ACLNN_SUCCESS);
    }
    {
        auto s = Make2dSpec();
        s.Groups(0);
        s.Exec(executor.get());
        EXPECT_EQ(CheckConvParams(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckConvTbcParams 合法 / 非法
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .Bias({16})
            .Exec(executor.get());
        EXPECT_EQ(CheckConvTbcParams(s.Engine()), ACLNN_SUCCESS);
    }
    {
        ConvSpec s;
        s.In({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .Bias({5})
            .Exec(executor.get());
        EXPECT_EQ(CheckConvTbcParams(s.Engine()), ACLNN_ERR_PARAM_INVALID);
    }
    // CheckConvDepthwise2dKernelSize
    {
        auto s = Make2dSpec();
        auto e = s.Engine();
        auto kernelSize = A({3, 3});
        EXPECT_EQ(CheckConvDepthwise2dKernelSize(e, kernelSize.get()), ACLNN_SUCCESS);
        auto badH = A({5, 3});
        EXPECT_EQ(CheckConvDepthwise2dKernelSize(e, badH.get()), ACLNN_ERR_PARAM_INVALID);
        auto badW = A({3, 5});
        EXPECT_EQ(CheckConvDepthwise2dKernelSize(e, badW.get()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvSpec s;
        s.In({1, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({16, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({1, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto e = s.Engine();
        auto kernelSize = A({99, 99});
        EXPECT_EQ(CheckConvDepthwise2dKernelSize(e, kernelSize.get()), ACLNN_SUCCESS);
    }
    // CheckConvDepthwise2dParams 合法
    {
        ConvSpec s;
        s.In({1, 16, 8, 8})
            .W({16, 1, 3, 3})
            .Out({1, 16, 6, 6})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .Bias({16})
            .Groups(16)
            .Exec(executor.get());
        EXPECT_EQ(CheckConvDepthwise2dParams(s.Engine()), ACLNN_SUCCESS);
    }
    // CheckParamsNullptrTbc
    {
        auto self = T({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto weight = T({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto bias = T({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto output = T({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(CheckParamsNullptrTbc("ut", self.get(), weight.get(), bias.get(), output.get()), ACLNN_SUCCESS);
    }
    // CheckOutputBiasShape
    {
        auto output = T({2, 16, 5}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto bias = T({5}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_TRUE(CheckOutputBiasShape("ut", output.get(), bias.get()));
        auto badBias = T({3}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_FALSE(CheckOutputBiasShape("ut", output.get(), badBias.get()));
        // 负维度
        auto negOutput = T({2, 16, 5}, ACL_FLOAT16, ACL_FORMAT_NCL);
        negOutput->SetViewShape(op::Shape({2, 16, -1}));
        EXPECT_FALSE(CheckOutputBiasShape("ut", negOutput.get(), bias.get()));
    }
    // CheckOutputBiasFormat
    {
        auto outputNd = T({2, 16, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto outputNcl = T({2, 16, 5}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto outputNchw = T({2, 16, 5, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        auto biasNd = T({5}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto biasNchw = T({5}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_TRUE(CheckOutputBiasFormat("ut", outputNd.get(), biasNd.get()));
        EXPECT_TRUE(CheckOutputBiasFormat("ut", outputNcl.get(), biasNd.get()));
        EXPECT_FALSE(CheckOutputBiasFormat("ut", outputNchw.get(), biasNd.get()));
        EXPECT_FALSE(CheckOutputBiasFormat("ut", outputNd.get(), biasNchw.get()));
    }
    // CheckOutputBiasDtype 与 CheckParamsEmpty
    {
        auto output = T({2, 16, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto bias = T({5}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto badDtype = T({5}, ACL_INT8, ACL_FORMAT_ND);
        EXPECT_TRUE(CheckOutputBiasDtype(output.get(), bias.get()));
        EXPECT_FALSE(CheckOutputBiasDtype(output.get(), badDtype.get()));
        EXPECT_EQ(CheckParamsEmpty("ut", output.get(), bias.get()), ACLNN_SUCCESS);
        EXPECT_EQ(CheckParamsEmpty("ut", output.get(), badDtype.get()), ACLNN_ERR_PARAM_INVALID);
    }
}

/* ============================ ProcessBias / CommonPreProcess / C04 ============================ */
TEST_F(conv_checker_cover_test, preprocess_and_bias_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    ConvolutionOpInfo opInfo{};
    opInfo.inputDtype = DataType::DT_FLOAT16;
    opInfo.inputFormat = Format::FORMAT_NC1HWC0;
    opInfo.weightDtype = DataType::DT_FLOAT16;
    opInfo.weightFormat = Format::FORMAT_FRACTAL_Z;
    opInfo.outputDtype = DataType::DT_FLOAT16;
    opInfo.outputFormat = Format::FORMAT_NC1HWC0;
    opInfo.biasDtype = DataType::DT_FLOAT;
    opInfo.biasFormat = Format::FORMAT_ND;

    // ProcessBias：空 bias；非空非转置；非空转置
    {
        const aclTensor* bias = nullptr;
        EXPECT_EQ(ProcessBias(bias, nullptr, opInfo, false, executor.get()), ACLNN_SUCCESS);
    }
    {
        auto biasTensor = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto contiguousBias = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        const aclTensor* bias = biasTensor.get();
        EXPECT_EQ(ProcessBias(bias, contiguousBias.get(), opInfo, false, executor.get()), ACLNN_SUCCESS);
        EXPECT_NE(bias, nullptr);
    }
    {
        auto biasTensor = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto contiguousBias = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        const aclTensor* bias = biasTensor.get();
        EXPECT_EQ(ProcessBias(bias, contiguousBias.get(), opInfo, true, executor.get()), ACLNN_SUCCESS);
        EXPECT_NE(bias, nullptr);
    }

    // CommonPreProcess：非连续输入 + 转置/非转置
    {
        auto input = T({1, 4, 8, 8});
        auto weight = T({4, 4, 3, 3});
        auto bias = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        const aclTensor* in = input.get();
        const aclTensor* w = weight.get();
        const aclTensor* b = bias.get();
        EXPECT_EQ(CommonPreProcess(in, w, b, 1, false, opInfo, false, true, executor.get()), ACLNN_SUCCESS);
    }
    {
        // changeFormat=true：本 TU 的 l0op 桩要求 storage format 与目标格式一致才放行，故用 NCHW 目标格式
        ConvolutionOpInfo opInfoT = opInfo;
        opInfoT.inputFormat = Format::FORMAT_NCHW;
        opInfoT.weightFormat = Format::FORMAT_NCHW;
        opInfoT.outputFormat = Format::FORMAT_NCHW;
        auto input = T({1, 4, 8, 8});
        auto weight = T({4, 4, 3, 3});
        auto bias = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        const aclTensor* in = input.get();
        const aclTensor* w = weight.get();
        const aclTensor* b = bias.get();
        EXPECT_EQ(CommonPreProcess(in, w, b, 1, true, opInfoT, true, true, executor.get()), ACLNN_SUCCESS);
    }
    {
        // inputDisContinuous = true 分支
        auto input = T({1, 4, 8, 8});
        auto weight = T({4, 4, 3, 3});
        const aclTensor* in = input.get();
        const aclTensor* w = weight.get();
        const aclTensor* b = nullptr;
        EXPECT_EQ(CommonPreProcess(in, w, b, 1, false, opInfo, false, true, executor.get(), true), ACLNN_SUCCESS);
    }
    {
        // contiguous = false 分支
        auto input = T({1, 4, 8, 8});
        auto weight = T({4, 4, 3, 3});
        const aclTensor* in = input.get();
        const aclTensor* w = weight.get();
        const aclTensor* b = nullptr;
        EXPECT_EQ(CommonPreProcess(in, w, b, 1, false, opInfo, false, false, executor.get()), ACLNN_SUCCESS);
    }

    // CommonPreProcessC04：weight dim1 != 4 走 pad 分支；bias 为空 / 非空；changeFormat false 分支
    // 说明：本可执行文件内 l0op::Transpose 被 matmul 白盒桩解析为返回 nullptr 的 hidden 桩，
    // C04 的 transpose 及之后分支无法在 UT 中完成，这里只覆盖到 transpose 失败返回。
    {
        ConvolutionOpInfo c04Info = opInfo;
        c04Info.inputFormat = Format::FORMAT_NCHW;
        c04Info.weightFormat = Format::FORMAT_FRACTAL_Z_C04;
        auto input = T({1, 3, 8, 8});
        auto weight = T({4, 3, 3, 3});
        auto bias = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        const aclTensor* in = input.get();
        const aclTensor* w = weight.get();
        const aclTensor* b = bias.get();
        EXPECT_NE(CommonPreProcessC04(in, w, b, 1, false, c04Info, true, true, executor.get()), ACLNN_SUCCESS);
    }
    {
        ConvolutionOpInfo c04Info = opInfo;
        c04Info.inputFormat = Format::FORMAT_NCHW;
        c04Info.weightFormat = Format::FORMAT_FRACTAL_Z_C04;
        auto input = T({1, 3, 8, 8});
        auto weight = T({4, 4, 3, 3});
        const aclTensor* in = input.get();
        const aclTensor* w = weight.get();
        const aclTensor* b = nullptr;
        EXPECT_NE(CommonPreProcessC04(in, w, b, 1, false, c04Info, true, true, executor.get()), ACLNN_SUCCESS);
        // changeFormat = false
        auto input2 = T({1, 3, 8, 8});
        auto weight2 = T({4, 4, 3, 3});
        const aclTensor* in2 = input2.get();
        const aclTensor* w2 = weight2.get();
        const aclTensor* b2 = nullptr;
        EXPECT_EQ(CommonPreProcessC04(in2, w2, b2, 1, false, c04Info, false, true, executor.get()), ACLNN_SUCCESS);
    }
}

/* ============================ DMA / C04 / 白名单 / 视图 helper ============================ */
TEST_F(conv_checker_cover_test, dma_and_c04_helpers)
{
    auto input = T({1, 16, 8, 8});
    auto weight = T({16, 16, 3, 3});
    auto output = T({1, 16, 6, 6});
    auto stride = A({1, 1});
    auto pad = A({0, 0, 0, 0});
    auto dilation = A({1, 1});
    auto pad2 = A({0, 0});

    // isNotDMAFromPad：2D pad 超限
    EXPECT_TRUE(isNotDMAFromPad(false, A({300, 0}).get()));
    EXPECT_TRUE(isNotDMAFromPad(false, A({0, 300}).get()));
    EXPECT_TRUE(isNotDMAFromPad(false, A({0, 0, 300, 0}).get()));
    EXPECT_FALSE(isNotDMAFromPad(false, A({0, 0}).get()));

    // isNotDMA：普通 / conv1d / DMA 超限 / 宽度超限
    EXPECT_TRUE(isNotDMA(input.get(), weight.get(), nullptr, output.get(), stride.get(), pad.get(), dilation.get()));
    {
        auto in1 = T({1, 16, 1, 8});
        auto w1 = T({16, 16, 1, 3});
        auto out1 = T({1, 16, 1, 6});
        EXPECT_TRUE(isNotDMA(in1.get(), w1.get(), nullptr, out1.get(), stride.get(), pad.get(), dilation.get()));
    }
    {
        auto bigStride = A({64, 1});
        EXPECT_FALSE(
            isNotDMA(input.get(), weight.get(), nullptr, output.get(), bigStride.get(), pad.get(), dilation.get()));
    }
    {
        // weightH * weightW * 4 对齐后超过 65535 -> alignResult false
        auto hugeWeight = T({16, 16, 128, 128});
        EXPECT_FALSE(
            isNotDMA(input.get(), hugeWeight.get(), nullptr, output.get(), stride.get(), pad.get(), dilation.get()));
    }
    {
        auto wideIn = T({1, 16, 8, 40000});
        auto wideOut = T({1, 16, 6, 39998});
        EXPECT_FALSE(
            isNotDMA(wideIn.get(), weight.get(), nullptr, wideOut.get(), stride.get(), pad.get(), dilation.get()));
    }
    // regbase 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        EXPECT_FALSE(
            isNotDMA(input.get(), weight.get(), nullptr, output.get(), stride.get(), pad.get(), dilation.get()));
    }

    // CanSwitchC04InBF16Scene / F16Scene
    {
        ConvolutionOpInfo bf16Info{};
        bf16Info.weightDtype = DataType::DT_BF16;
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        EXPECT_TRUE(CanSwitchC04InBF16Scene(bf16Info));
        SocVersionManager platform310p(SocVersion::ASCEND310P);
        EXPECT_FALSE(CanSwitchC04InBF16Scene(bf16Info));
    }
    {
        ConvolutionOpInfo f16Info{};
        f16Info.weightDtype = DataType::DT_FLOAT16;
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        (void)CanSwitchC04InF16Scene(f16Info);
        SocVersionManager platform310p(SocVersion::ASCEND310P);
        (void)CanSwitchC04InF16Scene(f16Info);
    }
    // CanSwitchC04：transposed / 非 NCHW / cin 超限 / 正常
    {
        EXPECT_FALSE(CanSwitchC04(input.get(), weight.get(), nullptr, output.get(), stride.get(), pad.get(),
                                  dilation.get(), 1, true));
        auto nhwcIn = T({1, 8, 8, 16}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_FALSE(CanSwitchC04(nhwcIn.get(), weight.get(), nullptr, output.get(), stride.get(), pad.get(),
                                  dilation.get(), 1, false));
        auto cin8 = T({1, 8, 8, 8});
        EXPECT_FALSE(CanSwitchC04(cin8.get(), weight.get(), nullptr, output.get(), stride.get(), pad.get(),
                                  dilation.get(), 1, false));
        auto cin3 = T({1, 3, 8, 8});
        EXPECT_TRUE(CanSwitchC04(cin3.get(), weight.get(), nullptr, output.get(), stride.get(), pad.get(),
                                 dilation.get(), 1, false));
    }
    // GetConvolutionOpFormat / GetConvolution3dOpFormat / GetConvolutionOpFormatC04
    {
        ConvolutionOpInfo info{};
        GetConvolutionOpFormat(info, input.get(), weight.get(), output.get());
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NC1HWC0);
        GetConvolution3dOpFormat(info, input.get(), weight.get(), output.get());
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NDC1HWC0);
        GetConvolutionOpFormatC04(info);
        EXPECT_EQ(info.weightFormat, Format::FORMAT_FRACTAL_Z_C04);
        NpuArchManager arch(NpuArch::DAV_3510);
        GetConvolutionOpFormat(info, input.get(), weight.get(), output.get());
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NCHW);
    }
}

TEST_F(conv_checker_cover_test, get_conv_op_info_branches)
{
    SocVersionManager platform(SocVersion::ASCEND910B);
    auto stride = A({1, 1});
    auto pad = A({0, 0, 0, 0});
    auto dilation = A({1, 1});

    // 普通 NCHW -> GetConvolutionOpFormat
    {
        auto input = T({1, 16, 8, 8});
        auto weight = T({16, 16, 3, 3});
        auto output = T({1, 16, 6, 6});
        ConvolutionOpInfo info{};
        GetConvOpInfo(input.get(), weight.get(), nullptr, output.get(), info, false, 1, stride.get(), pad.get(),
                      dilation.get(), 0);
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NC1HWC0);
    }
    // 白名单 case -> splitW 分支
    {
        auto input = T({1, 3, 1600, 3840}, ACL_BF16);
        auto weight = T({64, 3, 3, 3}, ACL_BF16);
        auto output = T({1, 64, 1600, 3840}, ACL_BF16);
        auto whitePad = A({1, 1, 1, 1});
        ConvolutionOpInfo info{};
        GetConvOpInfo(input.get(), weight.get(), nullptr, output.get(), info, false, 1, stride.get(), whitePad.get(),
                      dilation.get(), 0);
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NDC1HWC0);
    }
    // BF16 C04 分支（小 cin，非特殊 shape）
    {
        auto input = T({1, 3, 8, 8}, ACL_BF16);
        auto weight = T({4, 3, 3, 3}, ACL_BF16);
        auto output = T({1, 4, 6, 6}, ACL_BF16);
        ConvolutionOpInfo info{};
        GetConvOpInfo(input.get(), weight.get(), nullptr, output.get(), info, false, 1, stride.get(), pad.get(),
                      dilation.get(), 0);
        EXPECT_EQ(info.weightFormat, Format::FORMAT_FRACTAL_Z_C04);
    }
    // FP16 特殊 shape C04 分支
    {
        auto input = T({320, 3, 224, 224});
        auto weight = T({768, 3, 32, 32});
        auto output = T({320, 768, 7, 7});
        auto specialPad = A({0, 0, 0, 0});
        ConvolutionOpInfo info{};
        GetConvOpInfo(input.get(), weight.get(), nullptr, output.get(), info, false, 1, stride.get(), specialPad.get(),
                      dilation.get(), 0);
        EXPECT_EQ(info.weightFormat, Format::FORMAT_FRACTAL_Z_C04);
    }
    // splitW 分支（CanSwitchSplitW 成功）
    {
        auto input = T({1, 16, 1200, 20});
        auto weight = T({16, 16, 64, 1});
        auto output = T({1, 16, 1200, 1});
        auto swStride = A({63, 63});
        ConvolutionOpInfo info{};
        GetConvOpInfo(input.get(), weight.get(), nullptr, output.get(), info, false, 1, swStride.get(), pad.get(),
                      dilation.get(), 0);
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NDC1HWC0);
    }
    // GetConv3dOpInfo
    {
        auto input = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weight = T({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto output = T({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        ConvolutionOpInfo info{};
        GetConv3dOpInfo(input.get(), weight.get(), nullptr, output.get(), info, false, 0);
        EXPECT_EQ(info.inputFormat, Format::FORMAT_NDC1HWC0);
    }
}

TEST_F(conv_checker_cover_test, view_and_whitelist_helpers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = T({1, 4, 8, 8});
    auto weight = T({4, 4, 3, 3});
    auto output = T({1, 4, 6, 6});

    // View* 基础函数
    auto pad1 = A({1});
    auto pad2 = A({1, 2});
    auto pad4 = A({1, 2, 3, 4});
    auto badPad = A({1, 2, 3});
    EXPECT_NE(ViewConv1dPad1dAs4d(pad1.get(), executor.get()), nullptr);
    EXPECT_EQ(ViewConv1dPad1dAs4d(pad2.get(), executor.get()), nullptr);
    EXPECT_EQ(ViewConv1dPad1dAs4d(nullptr, executor.get()), nullptr);
    EXPECT_NE(ViewConv1dPad2dAs4d(pad2.get(), executor.get()), nullptr);
    EXPECT_NE(ViewConv2dPad2dAs4d(pad2.get(), executor.get()), nullptr);

    auto one = A({1});
    auto two = A({1, 2});
    EXPECT_NE(View1dAs2d(one.get(), 1, executor.get()), nullptr);
    EXPECT_EQ(View1dAs2d(two.get(), 1, executor.get()), nullptr);
    EXPECT_NE(View1dAs2dw(one.get(), 1, executor.get()), nullptr);
    EXPECT_EQ(View1dAs2dw(two.get(), 1, executor.get()), nullptr);
    EXPECT_NE(ViewValueAs1d(3, executor.get()), nullptr);
    {
        auto in3d = T({1, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        (void)View1dAs4d(in3d.get(), executor.get());
        (void)View3dAs4d(in3d.get(), executor.get());
        (void)View3dAs4dw(in3d.get(), executor.get());
        (void)View4dAs3d(input.get(), executor.get());
        (void)View4dAs3dw(input.get(), executor.get());
        FVector<int64_t> dims{0, 2, 3, 1};
        (void)Permute(input.get(), dims, executor.get());
        (void)ViewWithShape(input.get(), input->GetViewShape(), executor.get());
    }

    // ViewConv1dPad* / View1dAs4d 传 nullptr 时走失败分支
    (void)View3dAs4d(nullptr, executor.get());

    // CheckConv2dWithWeightFZ：FZ 权重 + 非 310P 报错；310P 下 dtype 不同报错；310P 下 dtype 相同成功
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto fzWeight = T({4, 4, 3, 3}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_Z);
        EXPECT_EQ(CheckConv2dWithWeightFZ("ut", input.get(), fzWeight.get()), ACLNN_ERR_PARAM_INVALID);
    }
    {
        SocVersionManager platform310p(SocVersion::ASCEND310P);
        auto fzWeight = T({4, 4, 3, 3}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_Z);
        auto f32Input = T({1, 4, 8, 8}, ACL_FLOAT);
        EXPECT_EQ(CheckConv2dWithWeightFZ("ut", f32Input.get(), fzWeight.get()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(CheckConv2dWithWeightFZ("ut", input.get(), fzWeight.get()), ACLNN_SUCCESS);
    }
    // 非 FZ 权重直接成功
    EXPECT_EQ(CheckConv2dWithWeightFZ("ut", input.get(), weight.get()), ACLNN_SUCCESS);

    // isSupportInputHWNC
    {
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_FLOAT16;
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        EXPECT_FALSE(isSupportInputHWNC(input.get(), info, 1));
        NpuArchManager arch(NpuArch::DAV_3510);
        EXPECT_FALSE(isSupportInputHWNC(input.get(), info, 2));
        auto badDtype = T({1, 4, 8, 8}, ACL_INT8);
        ConvolutionOpInfo badInfo = info;
        badInfo.inputDtype = DataType::DT_INT8;
        EXPECT_FALSE(isSupportInputHWNC(badDtype.get(), badInfo, 1));
        auto bigBatch = T({70000, 2, 8, 8});
        EXPECT_FALSE(isSupportInputHWNC(bigBatch.get(), info, 1));
        EXPECT_TRUE(isSupportInputHWNC(input.get(), info, 1));
    }

    // IsConv2DWhiteListCase
    {
        vector<int64_t> caseInfo = {
            static_cast<int64_t>(DataType::DT_BF16), 1, 3, 1600, 3840, 64, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1};
        auto s1 = A({1, 1});
        auto s2 = A({2, 2});
        auto s3 = A({3, 3});
        auto s1d = A({1});
        EXPECT_TRUE(IsConv2DWhiteListCase(caseInfo, CONV2D_WHITE_LIST, *s1.get()));
        EXPECT_TRUE(IsConv2DWhiteListCase(caseInfo, CONV2D_WHITE_LIST, *s2.get()));
        EXPECT_FALSE(IsConv2DWhiteListCase(caseInfo, CONV2D_WHITE_LIST, *s3.get()));
        EXPECT_FALSE(IsConv2DWhiteListCase(caseInfo, CONV2D_WHITE_LIST, *s1d.get()));
        vector<int64_t> other = {static_cast<int64_t>(DataType::DT_BF16), 1};
        EXPECT_FALSE(IsConv2DWhiteListCase(other, CONV2D_WHITE_LIST, *s1.get()));
    }
    // AddAclIntArrayToCaseInfo / AddTensorShapeToCaseInfo / ConstructCaseInfo
    {
        vector<int64_t> caseInfo;
        AddAclIntArrayToCaseInfo(*pad4.get(), caseInfo);
        AddTensorShapeToCaseInfo(*input.get(), caseInfo);
        EXPECT_EQ(caseInfo.size(), 8U);
        vector<int64_t> caseInfo2;
        auto whiteDilation = A({1, 1});
        Conv2DParams params{input.get(), weight.get(), pad4.get(), whiteDilation.get(), 1};
        ConstructCaseInfo(params, caseInfo2);
        EXPECT_FALSE(caseInfo2.empty());
    }
}

/* ============================ BMM 支持性与模式 ============================ */
TEST_F(conv_checker_cover_test, bmm_support_and_mode_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // IsSupportConvToBmm：非 910B 且非 regbase -> false
    {
        SocVersionManager platform310p(SocVersion::ASCEND310P);
        auto s = Make2dSpec();
        EXPECT_FALSE(IsSupportConvToBmm(s.Engine()));
    }
    // 910B 非 NCHW/NCDHW -> false
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 8, 8, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .W({4, 3, 3, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC)
            .Out({1, 6, 6, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_FALSE(IsSupportConvToBmm(s.Engine()));
    }
    // padding 非 0 -> false
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.Pad({1, 1});
        EXPECT_FALSE(IsSupportConvToBmm(s.Engine()));
    }
    // dilation 非 1 -> false
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.Dil({2, 2});
        EXPECT_FALSE(IsSupportConvToBmm(s.Engine()));
    }
    // transposed / groups -> false
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.Transposed(true);
        EXPECT_FALSE(IsSupportConvToBmm(s.Engine()));
        auto s2 = Make2dSpec();
        s2.Groups(2);
        EXPECT_FALSE(IsSupportConvToBmm(s2.Engine()));
    }
    // 910B 合法（NCHW，padding 0，dilation 1）
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        EXPECT_TRUE(IsSupportConvToBmm(s.Engine()));
    }
    // regbase：NCDHW 合法；HIFLOAT8 拒绝；NCHW 合法
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s5;
        s5.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Stride({1, 1, 1})
            .Pad({0, 0, 0})
            .Dil({1, 1, 1});
        EXPECT_TRUE(IsSupportConvToBmm(s5.Engine()));
        ConvSpec sHif;
        sHif.In({1, 4, 4, 4, 4}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW)
            .W({4, 4, 3, 3, 3}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW)
            .Out({1, 4, 2, 2, 2}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW)
            .Stride({1, 1, 1})
            .Pad({0, 0, 0})
            .Dil({1, 1, 1});
        EXPECT_FALSE(IsSupportConvToBmm(sHif.Engine()));
        auto s = Make2dSpec();
        EXPECT_TRUE(IsSupportConvToBmm(s.Engine()));
    }
    // GetConvToBmmMode：feature map == filter -> CONV_MM_FEATURE_MAP_EQ_FILTER；不等 -> CONV_NO_MM
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8}).W({8, 4, 8, 8}).Out({1, 8, 1, 1}).Stride({1, 1}).Pad({0, 0}).Dil({1, 1});
        EXPECT_EQ(GetConvToBmmMode(s.Engine()), ConvToBmmMode::CONV_MM_FEATURE_MAP_EQ_FILTER);
        auto s2 = Make2dSpec();
        EXPECT_EQ(GetConvToBmmMode(s2.Engine()), ConvToBmmMode::CONV_NO_MM);
    }

    // IsSupportConvTranspose1DToBmm / GetConvTranspose1DToBmmMode
    {
        // 非 regbase
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Transposed(true);
        EXPECT_FALSE(IsSupportConvTranspose1DToBmm(s.Engine()));
        EXPECT_EQ(GetConvTranspose1DToBmmMode(s.Engine()), ConvTranspose1DToBmmMode::CONVTRANSPOSE1D_NO_MM);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        // 合法：NCL + transposed + groups 1 + pad 0 + outputPadding 0 + dilation 1 + input L==1 + output L==weight L
        ConvSpec s;
        s.In({2, 4, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Transposed(true);
        EXPECT_TRUE(IsSupportConvTranspose1DToBmm(s.Engine()));
        EXPECT_EQ(GetConvTranspose1DToBmmMode(s.Engine()),
                  ConvTranspose1DToBmmMode::CONVTRANSPOSE1D_MM_FEATURE_MAP_EQ_FILTER);
        // 非 NCL
        ConvSpec sNchw;
        sNchw.In({2, 4, 8, 1})
            .W({4, 8, 1, 1})
            .Out({2, 8, 1, 1})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .OutPad({0, 0})
            .Transposed(true);
        EXPECT_FALSE(IsSupportConvTranspose1DToBmm(sNchw.Engine()));
        // HIFLOAT8
        ConvSpec sHif;
        sHif.In({2, 4, 8}, ACL_HIFLOAT8, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_HIFLOAT8, ACL_FORMAT_NCL)
            .Out({2, 8, 1}, ACL_HIFLOAT8, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Transposed(true);
        EXPECT_FALSE(IsSupportConvTranspose1DToBmm(sHif.Engine()));
        // 非转置
        ConvSpec sNoTrans;
        sNoTrans.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1});
        EXPECT_FALSE(IsSupportConvTranspose1DToBmm(sNoTrans.Engine()));
        // pad 非 0
        ConvSpec sPad;
        sPad.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({1})
            .Dil({1})
            .OutPad({0})
            .Transposed(true);
        EXPECT_FALSE(IsSupportConvTranspose1DToBmm(sPad.Engine()));
        // L != 1 且 bias 非空
        ConvSpec sBias;
        sBias.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Bias({8})
            .Transposed(true);
        EXPECT_FALSE(IsSupportConvTranspose1DToBmm(sBias.Engine()));
        // 合法但 output L != weight L -> NO_MM
        ConvSpec sL;
        sL.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 2}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Transposed(true);
        EXPECT_EQ(GetConvTranspose1DToBmmMode(sL.Engine()), ConvTranspose1DToBmmMode::CONVTRANSPOSE1D_NO_MM);
    }

    // CommonPostProcessForBmm / ViewWithShapeAndReformatND / CalcCountByAxisVec / GetAndCastConvolutionOpDtype
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto out = T({1, 8, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto convOut = T({1, 8, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
        const aclTensor* convOutPtr = convOut.get();
        // 本 TU 内 l0op::ViewCopy 是 matmul 白盒 hidden 桩（返回 nullptr），此处验证其失败返回
        EXPECT_EQ(CommonPostProcessForBmm(out.get(), convOutPtr, executor.get()), ACLNN_ERR_PARAM_NULLPTR);
    }
    {
        auto tensor = T({1, 8, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
        (void)ViewWithShapeAndReformatND(tensor.get(), {1, 8, 4}, executor.get());
    }
    {
        auto shape = op::Shape({1, 8, 4, 4});
        vector<int64_t> axes{1, 2, 3};
        EXPECT_EQ(CalcCountByAxisVec(shape, axes), 8 * 4 * 4);
    }
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto s = Make2dSpec();
        s.Exec(executor.get());
        auto e = s.Engine();
        EXPECT_EQ(GetAndCastConvolutionOpDtype(e, executor.get()), ACLNN_SUCCESS);
    }
    // GenInOutByConvToBmm：NCHW 与 NCDHW；含非 ND bias。
    // l0op::ReFormat 的 hidden 桩仅在 storage format 已等于目标 ND 时放行，故将参与 view/reformat 的
    // 张量 storage format 预置为 ND，view/逻辑 format 仍保持 NCHW/NCDHW 以覆盖对应分支。
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        ConvSpec s;
        s.In({1, 4, 8, 8})
            .W({8, 4, 8, 8})
            .Out({1, 8, 1, 1})
            .Stride({1, 1})
            .Pad({0, 0})
            .Dil({1, 1})
            .Bias({8}, ACL_FLOAT16, ACL_FORMAT_NCHW)
            .Exec(executor.get());
        s.input->SetStorageFormat(Format::FORMAT_ND);
        s.weight->SetStorageFormat(Format::FORMAT_ND);
        s.output->SetStorageFormat(Format::FORMAT_ND);
        s.bias->SetStorageFormat(Format::FORMAT_ND);
        auto e = s.Engine();
        BatchMatmulInput bmm{nullptr, nullptr, nullptr, nullptr, false, false};
        EXPECT_EQ(GenInOutByConvToBmm(e, ConvToBmmMode::CONV_MM_FEATURE_MAP_EQ_FILTER, bmm, executor.get()),
                  ACLNN_SUCCESS);
        EXPECT_NE(bmm.leftData, nullptr);
        EXPECT_NE(bmm.rightData, nullptr);
        EXPECT_NE(bmm.biasData, nullptr);
        EXPECT_NE(bmm.outputData, nullptr);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .W({4, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Out({1, 4, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW)
            .Stride({1, 1, 1})
            .Pad({0, 0, 0})
            .Dil({1, 1, 1})
            .Exec(executor.get());
        s.input->SetStorageFormat(Format::FORMAT_ND);
        s.weight->SetStorageFormat(Format::FORMAT_ND);
        s.output->SetStorageFormat(Format::FORMAT_ND);
        auto e = s.Engine();
        BatchMatmulInput bmm{nullptr, nullptr, nullptr, nullptr, false, false};
        EXPECT_EQ(GenInOutByConvToBmm(e, ConvToBmmMode::CONV_MM_FEATURE_MAP_EQ_FILTER, bmm, executor.get()),
                  ACLNN_SUCCESS);
    }
    // GenInOutByConvTranspose1DToBmm
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        ConvSpec s;
        s.In({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .W({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Out({2, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Stride({1})
            .Pad({0})
            .Dil({1})
            .OutPad({0})
            .Bias({8}, ACL_FLOAT16, ACL_FORMAT_NCL)
            .Transposed(true)
            .Exec(executor.get());
        s.input->SetStorageFormat(Format::FORMAT_ND);
        s.weight->SetStorageFormat(Format::FORMAT_ND);
        s.output->SetStorageFormat(Format::FORMAT_ND);
        s.bias->SetStorageFormat(Format::FORMAT_ND);
        auto e = s.Engine();
        BatchMatmulInput bmm{nullptr, nullptr, nullptr, nullptr, false, false};
        EXPECT_EQ(GenInOutByConvTranspose1DToBmm(e, ConvTranspose1DToBmmMode::CONVTRANSPOSE1D_MM_FEATURE_MAP_EQ_FILTER,
                                                 bmm, executor.get()),
                  ACLNN_SUCCESS);
        EXPECT_NE(bmm.leftData, nullptr);
        EXPECT_NE(bmm.rightData, nullptr);
        EXPECT_NE(bmm.biasData, nullptr);
        EXPECT_NE(bmm.outputData, nullptr);
    }
}

/* ============================ CreateConvolutionImpl / ExecuteConvImpl ============================ */
TEST_F(conv_checker_cover_test, create_convolution_impl_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto in4 = T({1, 4, 8, 8});
    auto w4 = T({4, 4, 3, 3});
    auto o4 = T({1, 4, 6, 6});
    auto stride2 = A({1, 1});
    auto pad2 = A({0, 0});
    auto dil2 = A({1, 1});
    auto outPad2 = A({0, 0});

    // tbc 分支
    {
        auto impl = AclnnConvolution::CreateConvolutionImpl(in4.get(), w4.get(), nullptr, stride2.get(), pad2.get(),
                                                            dil2.get(), false, true, nullptr, 1, 0, o4.get(),
                                                            executor.get(), "ut");
        EXPECT_NE(impl, nullptr);
    }
    // 非转置 4D / 3D / 1D / 非法维度
    EXPECT_NE(
        AclnnConvolution::CreateConvolutionImpl(in4.get(), w4.get(), nullptr, stride2.get(), pad2.get(), dil2.get(),
                                                false, false, nullptr, 1, 0, o4.get(), executor.get(), "ut"),
        nullptr);
    {
        auto in5 = T({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w5 = T({4, 4, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto o5 = T({1, 4, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto stride3 = A({1, 1, 1});
        auto pad3 = A({0, 0, 0});
        auto dil3 = A({1, 1, 1});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(in5.get(), w5.get(), nullptr, stride3.get(), pad3.get(), dil3.get(),
                                                    false, false, nullptr, 1, 0, o5.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        auto in3 = T({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w3 = T({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto o3 = T({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto stride1 = A({1});
        auto pad1 = A({0});
        auto dil1 = A({1});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(in3.get(), w3.get(), nullptr, stride1.get(), pad1.get(), dil1.get(),
                                                    false, false, nullptr, 1, 0, o3.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        auto in2 = T({2, 3});
        auto w2 = T({2, 3});
        auto o2 = T({2, 3});
        EXPECT_EQ(
            AclnnConvolution::CreateConvolutionImpl(in2.get(), w2.get(), nullptr, stride2.get(), pad2.get(), dil2.get(),
                                                    false, false, nullptr, 1, 0, o2.get(), executor.get(), "ut"),
            nullptr);
    }
    // 转置 1D / 2D / 3D / 非法维度
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto in3 = T({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w3 = T({4, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto o3 = T({2, 8, 10}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto stride1 = A({1});
        auto pad1 = A({0});
        auto dil1 = A({1});
        auto outPad1 = A({0});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(in3.get(), w3.get(), nullptr, stride1.get(), pad1.get(), dil1.get(),
                                                    true, false, outPad1.get(), 1, 0, o3.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in3 = T({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w3 = T({4, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto o3 = T({2, 8, 10}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto stride1 = A({1});
        auto pad1 = A({0});
        auto dil1 = A({1});
        auto outPad1 = A({0});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(in3.get(), w3.get(), nullptr, stride1.get(), pad1.get(), dil1.get(),
                                                    true, false, outPad1.get(), 1, 0, o3.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        SocVersionManager platform910b(SocVersion::ASCEND910B);
        auto inT = T({1, 4, 8, 8});
        auto wT = T({4, 8, 3, 3});
        auto oT = T({1, 8, 10, 10});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(inT.get(), wT.get(), nullptr, stride2.get(), pad2.get(), dil2.get(),
                                                    true, false, outPad2.get(), 1, 0, oT.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto inT = T({1, 4, 8, 8});
        auto wT = T({4, 8, 3, 3});
        auto oT = T({1, 8, 10, 10});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(inT.get(), wT.get(), nullptr, stride2.get(), pad2.get(), dil2.get(),
                                                    true, false, outPad2.get(), 1, 0, oT.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        auto in5 = T({1, 4, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w5 = T({4, 8, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto o5 = T({1, 8, 6, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto stride3 = A({1, 1, 1});
        auto pad3 = A({0, 0, 0});
        auto dil3 = A({1, 1, 1});
        auto outPad3 = A({0, 0, 0});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(in5.get(), w5.get(), nullptr, stride3.get(), pad3.get(), dil3.get(),
                                                    true, false, outPad3.get(), 1, 0, o5.get(), executor.get(), "ut"),
            nullptr);
    }
    {
        auto in2 = T({2, 3});
        auto w2 = T({2, 3});
        auto o2 = T({2, 3});
        EXPECT_EQ(
            AclnnConvolution::CreateConvolutionImpl(in2.get(), w2.get(), nullptr, stride2.get(), pad2.get(), dil2.get(),
                                                    true, false, outPad2.get(), 1, 0, o2.get(), executor.get(), "ut"),
            nullptr);
    }
    // 310P 上 3D -> 2D 转换分支
    {
        SocVersionManager platform310p(SocVersion::ASCEND310P);
        auto in5 = T({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w5 = T({4, 4, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto o5 = T({1, 4, 1, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto stride3 = A({1, 1, 1});
        auto pad3 = A({0, 0, 0});
        auto dil3 = A({1, 1, 1});
        EXPECT_NE(
            AclnnConvolution::CreateConvolutionImpl(in5.get(), w5.get(), nullptr, stride3.get(), pad3.get(), dil3.get(),
                                                    false, false, nullptr, 1, 0, o5.get(), executor.get(), "ut"),
            nullptr);
    }
}

TEST_F(conv_checker_cover_test, execute_conv_impl_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto in = T({1, 4, 8, 8});
    auto w = T({4, 4, 3, 3});
    auto out = T({1, 4, 6, 6});
    auto stride = A({1, 1});
    auto pad = A({0, 0});
    auto dil = A({1, 1});

    // nullptr
    EXPECT_EQ(AclnnConvolution::ExecuteConvImpl(nullptr), ACLNN_ERR_INNER);

    auto makeImpl = [&](aclnnStatus pre, aclnnStatus impl, aclnnStatus post) {
        return std::make_shared<FakeConvImpl>(pre, impl, post, in.get(), w.get(), nullptr, stride.get(), pad.get(),
                                              dil.get(), nullptr, out.get(), executor.get());
    };
    // PreProcess 失败
    EXPECT_EQ(AclnnConvolution::ExecuteConvImpl(makeImpl(ACLNN_ERR_PARAM_INVALID, ACLNN_SUCCESS, ACLNN_SUCCESS)),
              ACLNN_ERR_PARAM_INVALID);
    // Impl 失败
    EXPECT_EQ(AclnnConvolution::ExecuteConvImpl(makeImpl(ACLNN_SUCCESS, ACLNN_ERR_RUNTIME_ERROR, ACLNN_SUCCESS)),
              ACLNN_ERR_RUNTIME_ERROR);
    // PostProcess 失败
    EXPECT_EQ(AclnnConvolution::ExecuteConvImpl(makeImpl(ACLNN_SUCCESS, ACLNN_SUCCESS, ACLNN_ERR_INNER)),
              ACLNN_ERR_INNER);
    // 全成功
    EXPECT_EQ(AclnnConvolution::ExecuteConvImpl(makeImpl(ACLNN_SUCCESS, ACLNN_SUCCESS, ACLNN_SUCCESS)), ACLNN_SUCCESS);
}

/* ============================ aclnn 入口直接调用分支 ============================ */
TEST_F(conv_checker_cover_test, aclnn_entry_direct_branches)
{
    // 空指针校验
    EXPECT_EQ(conv_cover_aclnnConvolutionGetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                                                          nullptr, 1, nullptr, 0, nullptr, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);

    // 合法 4D 非转置：走完整创建流程（可能因内部 infer shape 失败，但覆盖入口分支）
    {
        auto executor = CREATE_EXECUTOR();
        ASSERT_NE(executor.get(), nullptr);
        auto in = T({1, 4, 8, 8});
        auto w = T({4, 4, 3, 3});
        auto out = T({1, 4, 6, 6});
        auto stride = A({1, 1});
        auto pad = A({0, 0});
        auto dil = A({1, 1});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, stride.get(), pad.get(),
                                                          dil.get(), false, nullptr, 1, out.get(), 0, &ws, &exec);
    }
    // 合法 4D 转置：走 CreateConvolutionImpl 转置路径
    {
        auto in = T({1, 4, 8, 8});
        auto w = T({4, 8, 3, 3});
        auto out = T({1, 8, 10, 10});
        auto stride = A({1, 1});
        auto pad = A({0, 0});
        auto dil = A({1, 1});
        auto outPad = A({0, 0});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, stride.get(), pad.get(),
                                                          dil.get(), true, outPad.get(), 1, out.get(), 0, &ws, &exec);
    }
    // 合法 1D 非转置 / 转置
    {
        auto in = T({2, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w = T({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto out = T({2, 16, 6}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto stride = A({1});
        auto pad = A({0});
        auto dil = A({1});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, stride.get(), pad.get(),
                                                          dil.get(), false, nullptr, 1, out.get(), 0, &ws, &exec);
    }
    {
        auto in = T({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w = T({4, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto out = T({2, 8, 10}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto stride = A({1});
        auto pad = A({0});
        auto dil = A({1});
        auto outPad = A({0});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, stride.get(), pad.get(),
                                                          dil.get(), true, outPad.get(), 1, out.get(), 0, &ws, &exec);
    }
    // 空 tensor 分支（输入含 0 维，走 else "Input is zero tensor"）
    {
        auto in = T({1, 4, 0, 8});
        auto w = T({4, 4, 3, 3});
        auto out = T({1, 4, 0, 6});
        auto stride = A({1, 1});
        auto pad = A({0, 0});
        auto dil = A({1, 1});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, stride.get(), pad.get(),
                                                          dil.get(), false, nullptr, 1, out.get(), 0, &ws, &exec);
    }
    // ConvTbc 入口：空指针
    {
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        EXPECT_EQ(conv_cover_aclnnConvTbcGetWorkspaceSize(nullptr, nullptr, nullptr, 0, nullptr, 0, &ws, &exec),
                  ACLNN_ERR_PARAM_NULLPTR);
    }
    // ConvDepthwise2d 入口：空指针
    {
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        EXPECT_EQ(conv_cover_aclnnConvDepthwise2dGetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                  nullptr, nullptr, 0, &ws, &exec),
                  ACLNN_ERR_PARAM_NULLPTR);
    }
    // phase2 入口
    EXPECT_EQ(conv_cover_aclnnConvolution(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(conv_cover_aclnnConvTbc(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(conv_cover_aclnnConvDepthwise2d(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

/* ============================ 补充高价值内部 helper / 注册 / 分支 ============================ */
TEST_F(conv_checker_cover_test, l0_registration_and_pointwise_helpers)
{
    // RegisterTransposedConvL0Functions 两个格式各注册一次
    {
        std::map<std::string, L0FUNCTION> l0Functions;
        AclnnConvolution::RegisterTransposedConvL0Functions(l0Functions, ge::FORMAT_NCHW);
        EXPECT_FALSE(l0Functions.empty());
        std::map<std::string, L0FUNCTION> l0Functions2;
        AclnnConvolution::RegisterTransposedConvL0Functions(l0Functions2, ge::FORMAT_NC1HWC0);
        EXPECT_FALSE(l0Functions2.empty());
    }
    // CheckPointWise / NeedPointWiseKernel
    {
        auto ones = A({1, 1});
        auto mixed = A({1, 2});
        EXPECT_TRUE(CheckPointWise(ones.get(), 1));
        EXPECT_FALSE(CheckPointWise(mixed.get(), 1));
        auto zeros = A({0, 0});
        auto stride2 = A({2, 2});
        auto dilation2 = A({2, 2});
        auto weight3 = T({4, 4, 3, 3});
        auto weight1 = T({4, 4, 1, 1});
        EXPECT_FALSE(NeedPointWiseKernel(weight1.get(), ones.get(), zeros.get(), ones.get(), 2));
        EXPECT_FALSE(NeedPointWiseKernel(weight1.get(), ones.get(), zeros.get(), dilation2.get(), 1));
        EXPECT_FALSE(NeedPointWiseKernel(weight1.get(), stride2.get(), zeros.get(), ones.get(), 1));
        EXPECT_FALSE(NeedPointWiseKernel(weight1.get(), ones.get(), ones.get(), ones.get(), 1));
        EXPECT_FALSE(NeedPointWiseKernel(weight3.get(), ones.get(), zeros.get(), ones.get(), 1));
        EXPECT_TRUE(NeedPointWiseKernel(weight1.get(), ones.get(), zeros.get(), ones.get(), 1));
    }
    // PointWiseKernelBeyondLimits
    {
        auto small = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto big = T({1, 16, 64, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(PointWiseKernelBeyondLimits(small.get()));
        EXPECT_TRUE(PointWiseKernelBeyondLimits(big.get()));
    }
    // CheckShapeByDim：合法 / 非法
    {
        auto inMeta = MakeMeta({1, 4, 8, 8});
        auto wMeta = MakeMeta({4, 4, 3, 3});
        EXPECT_EQ(CheckShapeByDim("ut", inMeta, wMeta), ACLNN_SUCCESS);
        auto badIn = MakeMeta({1, 4, 8, 8});
        badIn.n_ = -1;
        EXPECT_EQ(CheckShapeByDim("ut", badIn, wMeta), ACLNN_ERR_PARAM_INVALID);
        auto badW = MakeMeta({4, 4, 3, 3});
        badW.c_ = -1;
        EXPECT_EQ(CheckShapeByDim("ut", inMeta, badW), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(conv_checker_cover_test, output_dtype_and_n2h_transpose_helpers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // PreProcessCheckOutputDtype：input/output dtype 不一致；bias + hif8/f8 输出；合法
    {
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_FLOAT16;
        info.outputDtype = DataType::DT_FLOAT;
        EXPECT_EQ(AclnnConvolution::PreProcessCheckOutputDtype(nullptr, info, "ut"), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_HIFLOAT8;
        info.outputDtype = DataType::DT_HIFLOAT8;
        auto bias = T({4}, ACL_FLOAT, ACL_FORMAT_ND);
        EXPECT_EQ(AclnnConvolution::PreProcessCheckOutputDtype(bias.get(), info, "ut"), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_FLOAT8_E4M3FN;
        info.outputDtype = DataType::DT_FLOAT8_E4M3FN;
        auto bias = T({4}, ACL_FLOAT, ACL_FORMAT_ND);
        EXPECT_EQ(AclnnConvolution::PreProcessCheckOutputDtype(bias.get(), info, "ut"), ACLNN_ERR_PARAM_INVALID);
    }
    {
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_FLOAT16;
        info.outputDtype = DataType::DT_FLOAT16;
        auto bias = T({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_EQ(AclnnConvolution::PreProcessCheckOutputDtype(bias.get(), info, "ut"), ACLNN_SUCCESS);
        EXPECT_EQ(AclnnConvolution::PreProcessCheckOutputDtype(nullptr, info, "ut"), ACLNN_SUCCESS);
    }

    // CheckN2HAndTranspose：regbase 下 N2H L1 probe 返回 false（platformInfo 为空），随后走
    // preTranspose 分支；l0op::Transpose 在本 TU 为返回 nullptr 的 hidden 桩，安全返回错误码。
    // 非 regbase 会进入 N2HChangeInput（内部 Transpose 空指针解引用），UT 桩环境不可调用。
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto inputHolder = T({1500, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weightHolder = T({16, 16, 1, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto stride3 = A({1, 1, 1});
        auto pad3 = A({0, 0, 0});
        auto dilation3 = A({1, 1, 1});
        auto outPad3 = A({0, 0, 0});
        const aclTensor* input = inputHolder.get();
        const aclTensor* weight = weightHolder.get();
        TransposeAdaptParam params{nullptr};
        GetConv3DTransposeAdapterParam(input, stride3.get(), pad3.get(), dilation3.get(), outPad3.get(), executor.get(),
                                       &params);
        EXPECT_EQ(AclnnConvolution::CheckN2HAndTranspose(input, weight, 1, executor.get(), &params),
                  ACLNN_ERR_INNER_NULLPTR);
    }

    // GetConvTransposeLocalMemSize / ShouldUseConvTranspose2D/3DVecFallback / wrapper
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        uint64_t l1Size = 0;
        EXPECT_FALSE(AclnnConvolution::GetConvTransposeLocalMemSize(l1Size));
        auto input = T({1, 16, 8, 8});
        auto weight = T({16, 16, 3, 3});
        auto output = T({1, 16, 10, 10});
        EXPECT_FALSE(
            AclnnConvolution::ShouldUseConvTranspose2DVecFallback(input.get(), weight.get(), nullptr, output.get()));
        auto stride = A({1, 1});
        auto dilation = A({1, 1});
        auto input5 = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weight5 = T({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto output5 = T({1, 16, 6, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(AclnnConvolution::ShouldUseConvTranspose3DVecFallback(input5.get(), weight5.get(), output5.get(),
                                                                           stride.get(), dilation.get()));
        // wrapper 合法 NCDHW 输出
        auto outInfo = AclnnConvolution::GetConvTransposeVecFallbackOutputInfo(output5.get(), executor.get());
        EXPECT_NE(outInfo, nullptr);
        // wrapper 非法输出
        auto badOut = T({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        badOut->SetOriginalFormat(Format::FORMAT_NHWC);
        EXPECT_EQ(AclnnConvolution::GetConvTransposeVecFallbackOutputInfo(badOut.get(), executor.get()), nullptr);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto input = T({1, 16, 8, 8});
        auto weight = T({16, 16, 3, 3});
        auto output = T({1, 16, 10, 10});
        EXPECT_FALSE(
            AclnnConvolution::ShouldUseConvTranspose2DVecFallback(input.get(), weight.get(), nullptr, output.get()));
        auto stride = A({1, 1});
        auto dilation = A({1, 1});
        auto input5 = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weight5 = T({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto output5 = T({1, 16, 6, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(AclnnConvolution::ShouldUseConvTranspose3DVecFallback(input5.get(), weight5.get(), output5.get(),
                                                                           stride.get(), dilation.get()));
    }
}

TEST_F(conv_checker_cover_test, get_conv_dtype_and_common_conv_impl)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // UpdateInputDtype：DAV_3510 + transposed + bias -> bias 强制 FP32
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto input = T({1, 4, 8, 8});
        auto weight = T({4, 8, 3, 3});
        auto bias = T({8}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto output = T({1, 8, 10, 10});
        ConvolutionOpInfo info{};
        GetConvolutionOpDtype(input.get(), weight.get(), bias.get(), output.get(), info, true, 0);
        EXPECT_EQ(info.biasDtype, DataType::DT_FLOAT);
    }
    // UpdateInputDtype：910B transposed + bias（走 GetUpperFloatDataType 分支）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto input = T({1, 4, 8, 8});
        auto weight = T({4, 8, 3, 3});
        auto bias = T({8}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto output = T({1, 8, 10, 10});
        ConvolutionOpInfo info{};
        GetConvolutionOpDtype(input.get(), weight.get(), bias.get(), output.get(), info, true, 0);
        EXPECT_EQ(info.biasDtype, DataType::DT_FLOAT16);
    }
    // 非 transposed + BF16 + 非 regbase -> bias 转 FP32
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto input = T({1, 4, 8, 8}, ACL_BF16);
        auto weight = T({4, 4, 3, 3}, ACL_BF16);
        auto bias = T({4}, ACL_BF16, ACL_FORMAT_ND);
        auto output = T({1, 4, 6, 6}, ACL_BF16);
        ConvolutionOpInfo info{};
        GetConvolutionOpDtype(input.get(), weight.get(), bias.get(), output.get(), info, false, 0);
        EXPECT_EQ(info.biasDtype, DataType::DT_FLOAT);
    }
    // 非 transposed + HIFLOAT8 + regbase -> bias 转 FP32
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto input = T({1, 4, 8, 8}, ACL_HIFLOAT8);
        auto weight = T({4, 4, 3, 3}, ACL_HIFLOAT8);
        auto bias = T({4}, ACL_FLOAT, ACL_FORMAT_ND);
        auto output = T({1, 4, 6, 6}, ACL_HIFLOAT8);
        ConvolutionOpInfo info{};
        GetConvolutionOpDtype(input.get(), weight.get(), bias.get(), output.get(), info, false, 0);
        EXPECT_EQ(info.biasDtype, DataType::DT_FLOAT);
    }

    // CommonConvImpl：非 regbase 正常调用；regbase 正常调用；空 map 失败分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto input = T({1, 16, 8, 8});
        auto weight = T({16, 16, 3, 3});
        auto output = T({1, 16, 6, 6});
        auto stride = A({1, 1});
        auto pad = A({0, 0, 0, 0});
        auto dilation = A({1, 1});
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_FLOAT16;
        info.inputFormat = Format::FORMAT_NC1HWC0;
        info.weightDtype = DataType::DT_FLOAT16;
        info.weightFormat = Format::FORMAT_FRACTAL_Z;
        info.outputDtype = DataType::DT_FLOAT16;
        info.outputFormat = Format::FORMAT_NC1HWC0;
        info.biasDtype = DataType::DT_FLOAT;
        info.biasFormat = Format::FORMAT_ND;
        std::map<std::string, L0FUNCTION> l0Functions;
        AclnnConvolution::RegisterConv2dL0Functions(l0Functions);
        const aclTensor* convOut = nullptr;
        auto ret = AclnnConvolution::CommonConvImpl(l0Functions, info, input.get(), weight.get(), nullptr, stride.get(),
                                                    pad.get(), dilation.get(), false, nullptr, 1, false, executor.get(),
                                                    convOut, "conv fail");
        EXPECT_EQ(ret, ACLNN_SUCCESS);
        EXPECT_NE(convOut, nullptr);
        // 空 map -> ConvL0Warper 未匹配 -> 失败
        std::map<std::string, L0FUNCTION> emptyMap;
        const aclTensor* convOut2 = nullptr;
        auto ret2 = AclnnConvolution::CommonConvImpl(emptyMap, info, input.get(), weight.get(), nullptr, stride.get(),
                                                     pad.get(), dilation.get(), false, nullptr, 1, false,
                                                     executor.get(), convOut2, "conv fail");
        EXPECT_EQ(ret2, ACLNN_ERR_RUNTIME_ERROR);
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto input = T({1, 16, 8, 8});
        auto weight = T({16, 16, 3, 3});
        auto stride = A({1, 1});
        auto pad = A({0, 0, 0, 0});
        auto dilation = A({1, 1});
        ConvolutionOpInfo info{};
        info.inputDtype = DataType::DT_FLOAT16;
        info.inputFormat = Format::FORMAT_NCHW;
        info.weightDtype = DataType::DT_FLOAT16;
        info.weightFormat = Format::FORMAT_NCHW;
        info.outputDtype = DataType::DT_FLOAT16;
        info.outputFormat = Format::FORMAT_NCHW;
        std::map<std::string, L0FUNCTION> l0Functions;
        AclnnConvolution::RegisterConv2dL0Functions(l0Functions);
        const aclTensor* convOut = nullptr;
        (void)AclnnConvolution::CommonConvImpl(l0Functions, info, input.get(), weight.get(), nullptr, stride.get(),
                                               pad.get(), dilation.get(), false, nullptr, 1, false, executor.get(),
                                               convOut, "conv fail");
        // regbase 空 map -> L0FuncWarperByOpType 未匹配
        std::map<std::string, L0FUNCTION> emptyMap;
        const aclTensor* convOut2 = nullptr;
        EXPECT_EQ(AclnnConvolution::CommonConvImpl(emptyMap, info, input.get(), weight.get(), nullptr, stride.get(),
                                                   pad.get(), dilation.get(), false, nullptr, 1, false, executor.get(),
                                                   convOut2, "conv fail"),
                  ACLNN_ERR_RUNTIME_ERROR);
    }
}

/* ============================ 第三轮：可达（C 类）分支白盒直调 ============================ */
TEST_F(conv_checker_cover_test, conv_impl_preprocess_direct_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // Conv2dImpl::PreProcess：padding 维度非法（2D 输入仅接受 2/4 维；此处直接构造 1 维绕过 DimChecker）
    {
        auto in = T({1, 4, 8, 8});
        auto w = T({4, 4, 3, 3});
        auto out = T({1, 4, 6, 6});
        auto st = A({1, 1});
        auto pd = A({0});
        auto dl = A({1, 1});
        auto impl = std::make_shared<AclnnConvolution::Conv2dImpl>(in.get(), w.get(), nullptr, st.get(), pd.get(),
                                                                   dl.get(), false, nullptr, 1, out.get(), false, 0,
                                                                   executor.get(), "ut_conv2d_pad");
        EXPECT_NE(impl->PreProcess(), ACLNN_SUCCESS);
    }

    // Conv2dImpl::PreProcess：regbase + HWNC 非连续 stride 分支（inputDisContinuous=true）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = TensorDesc({1, 4, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW, {4, 1, 32, 4}, 0, {8, 8, 1, 4}).ToAclType();
        ASSERT_NE(in.get(), nullptr);
        auto w = T({4, 4, 3, 3});
        auto out = T({1, 4, 6, 6});
        auto st = A({1, 1});
        auto pd = A({0, 0});
        auto dl = A({1, 1});
        auto impl = std::make_shared<AclnnConvolution::Conv2dImpl>(in.get(), w.get(), nullptr, st.get(), pd.get(),
                                                                   dl.get(), false, nullptr, 1, out.get(), false, 0,
                                                                   executor.get(), "ut_conv2d_hwnc");
        EXPECT_EQ(impl->PreProcess(), ACLNN_SUCCESS);
        // Impl：HWNC 分支将 storage shape 改写为 {H,W,N,C}，Conv2dWithFlag 的 INFER_SHAPE 失败，
        // 命中 Impl 的 convOut==nullptr 失败分支（4421-4422）。
        EXPECT_NE(impl->Impl(), ACLNN_SUCCESS);
    }

    // Conv2dImpl::Impl：regbase + HIFLOAT8（L0 函数未注册 / INFER_SHAPE 不支持 -> convOut==nullptr）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 16, 8, 8}, ACL_HIFLOAT8);
        auto w = T({16, 16, 3, 3}, ACL_HIFLOAT8);
        auto out = T({1, 16, 6, 6}, ACL_HIFLOAT8);
        auto st = A({1, 1});
        auto pd = A({0, 0});
        auto dl = A({1, 1});
        auto impl = std::make_shared<AclnnConvolution::Conv2dImpl>(in.get(), w.get(), nullptr, st.get(), pd.get(),
                                                                   dl.get(), false, nullptr, 1, out.get(), false, 0,
                                                                   executor.get(), "ut_conv2d_hif8");
        EXPECT_EQ(impl->PreProcess(), ACLNN_SUCCESS);
        // regbase + HIFLOAT8：Conv2dV2 路径可完成 INFER_SHAPE（Impl 成功）
        EXPECT_EQ(impl->Impl(), ACLNN_SUCCESS);
    }

    // Conv1dImpl::PreProcess：padding 维度非法（1D 输入仅接受 1/2 维）
    {
        auto in = T({2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w = T({8, 8, 3}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto out = T({2, 8, 10}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto st = A({1});
        auto pd = A({0, 0, 0});
        auto dl = A({1});
        auto impl = std::make_shared<AclnnConvolution::Conv1dImpl>(in.get(), w.get(), nullptr, st.get(), pd.get(),
                                                                   dl.get(), false, nullptr, 1, out.get(), false, 0,
                                                                   executor.get(), "ut_conv1d_pad");
        EXPECT_NE(impl->PreProcess(), ACLNN_SUCCESS);
    }

    // ConvTranspose2dTo3dImpl::PreProcess：2D->3D 转换要求 padding 为 2 或 4 维
    {
        auto in = T({1, 8, 8, 8});
        auto w = T({8, 8, 3, 3});
        auto out = T({1, 8, 10, 10});
        auto st = A({1, 1});
        auto pd = A({0});
        auto dl = A({1, 1});
        auto op = A({0, 0});
        auto impl = std::make_shared<AclnnConvolution::ConvTranspose2dTo3dImpl>(
            in.get(), w.get(), nullptr, st.get(), pd.get(), dl.get(), true, op.get(), 1, out.get(), false, 0,
            executor.get(), "ut_conv2dto3d_pad");
        EXPECT_NE(impl->PreProcess(), ACLNN_SUCCESS);
    }
}

TEST_F(conv_checker_cover_test, conv3d_impl_need_transpose_direct_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto st = A({1, 1, 1});
    auto pd = A({0, 0, 0});
    auto dl = A({1, 1, 1});

    auto run3d = [&](const aclTensor* in, const aclTensor* w, aclTensor* out, int64_t groups = 1,
                     bool transposed = false) {
        auto impl = std::make_shared<AclnnConvolution::Conv3dImpl>(in, w, nullptr, st.get(), pd.get(), dl.get(),
                                                                   transposed, nullptr, groups, out, false, 0,
                                                                   executor.get(), "ut_conv3d");
        return impl->PreProcess();
    };

    // 非 3510（910B）-> NeedTransposeWeightToDHWCN 立即返回 false；随后 TransData 因白盒桩失败
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto in = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_NE(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
    // 3510 groups>1 -> transposed/groups/pointwise 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 8, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({8, 2, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 8, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get(), 4), ACLNN_SUCCESS);
    }
    // 3510 transposed=true -> transposed 分支（直接构造，绕过分派）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 8, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({8, 8, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 8, 6, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get(), 1, true), ACLNN_SUCCESS);
    }
    // 3510 FLOAT 输入 -> inputDtype 非 fp16/bf16 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 64, 4, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        auto w = T({64, 64, 3, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        auto out = T({1, 64, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
    // 3510 输入 storage 非 NCDHW -> input/output 格式分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 64, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        in->SetStorageFormat(Format::FORMAT_NCHW);
        auto w = T({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 64, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
    // 3510 weight storage 非 NCDHW -> weight 格式分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 64, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        w->SetStorageFormat(Format::FORMAT_NCHW);
        auto out = T({1, 64, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
    // 3510 weight 4 维 -> weight dim != 5 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 64, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({64, 64, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 64, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
    // 3510 weight 过小（numel < 32768）-> kernelSize/numel 阈值分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_EQ(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
    // 3510 weight 足够大 -> NeedTransposeWeightToDHWCN 返回 true，进入 TransposeWeightToDHWCN
    // （白盒 TU 内 Transpose hidden 桩返回 nullptr -> 返回失败，覆盖 TransposeWeightToDHWCN 失败分支）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = T({1, 64, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 64, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_NE(run3d(in.get(), w.get(), out.get()), ACLNN_SUCCESS);
    }
}

TEST_F(conv_checker_cover_test, conv3d_to_2d_predicate_and_entry_direct_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // CanConv3dToConv2dOn310P 的 false 分支
    {
        SocVersionManager platform(SocVersion::ASCEND310P);
        auto in = T({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({4, 4, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 4, 1, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto pad = A({0, 0, 0});
        auto padD1 = A({1, 0, 0});
        auto pad1 = A({0});
        // 空指针分支
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(nullptr, w.get(), pad.get(), false, out.get()));
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), nullptr, pad.get(), false, out.get()));
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), w.get(), nullptr, false, out.get()));
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), w.get(), pad.get(), false, nullptr));
        // 合法基准
        EXPECT_TRUE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), w.get(), pad.get(), false, out.get()));
        // storage format 非 NCDHW
        auto inNchw = T({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        inNchw->SetStorageFormat(Format::FORMAT_NCHW);
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(inNchw.get(), w.get(), pad.get(), false, out.get()));
        auto wNchw = T({4, 4, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        wNchw->SetStorageFormat(Format::FORMAT_NCHW);
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), wNchw.get(), pad.get(), false, out.get()));
        // D != 1（input / weight / output）
        auto inD2 = T({1, 4, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(inD2.get(), w.get(), pad.get(), false, out.get()));
        auto wD2 = T({4, 4, 2, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), wD2.get(), pad.get(), false, out.get()));
        auto outD2 = T({1, 4, 2, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), w.get(), pad.get(), false, outD2.get()));
        // padding 维度非 3 或 padD != 0
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), w.get(), pad1.get(), false, out.get()));
        EXPECT_FALSE(AclnnConvolution::CanConv3dToConv2dOn310P(in.get(), w.get(), padD1.get(), false, out.get()));
    }

    // Conv3dImpl 入口：910B 合法 3D 卷积（PreProcess 中 TransData 白盒桩失败，覆盖入口/分派）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto in = T({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto st = A({1, 1, 1});
        auto pd = A({0, 0, 0});
        auto dl = A({1, 1, 1});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, st.get(), pd.get(), dl.get(),
                                                          false, nullptr, 1, out.get(), 0, &ws, &exec);
    }

    // Conv3dTo2dImpl 入口：310P 合法 D==1 3D 卷积（分派到 Conv3dTo2dImpl）
    {
        SocVersionManager platform(SocVersion::ASCEND310P);
        auto in = T({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = T({4, 4, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto out = T({1, 4, 1, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto st = A({1, 1, 1});
        auto pd = A({0, 0, 0});
        auto dl = A({1, 1, 1});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, st.get(), pd.get(), dl.get(),
                                                          false, nullptr, 1, out.get(), 0, &ws, &exec);
    }
}

TEST_F(conv_checker_cover_test, conv2d_entry_c04_impl_post_failure_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // 910B C04 路径：storage format 预置为 NC1HWC0 / FRACTAL_Z_C04，使白盒 TU 内 TransData 放行，
    // 从而走到 Impl/PostProcess 失败分支（Conv2d5HdFp16 -> INFER_SHAPE 或 ViewCopy 失败）。
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto in = T({1, 4, 8, 8});
        in->SetStorageFormat(Format::FORMAT_NC1HWC0);
        auto w = T({8, 4, 3, 3});
        w->SetStorageFormat(Format::FORMAT_FRACTAL_Z_C04);
        auto outNchw = T({1, 8, 6, 6});
        auto st = A({1, 1});
        auto pd = A({0, 0});
        auto dl = A({1, 1});
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, st.get(), pd.get(), dl.get(),
                                                          false, nullptr, 1, outNchw.get(), 0, &ws, &exec);
        // output storage 也为 NC1HWC0：使 PostProcess 的 TransData 放行，后续 ViewCopy 桩返回 nullptr
        auto outNc = T({1, 8, 6, 6});
        outNc->SetStorageFormat(Format::FORMAT_NC1HWC0);
        ws = 0;
        exec = nullptr;
        (void)conv_cover_aclnnConvolutionGetWorkspaceSize(in.get(), w.get(), nullptr, st.get(), pd.get(), dl.get(),
                                                          false, nullptr, 1, outNc.get(), 0, &ws, &exec);
    }
}
