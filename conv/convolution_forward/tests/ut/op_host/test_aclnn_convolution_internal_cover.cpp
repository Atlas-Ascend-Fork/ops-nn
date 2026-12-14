/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_convolution_internal_cover.cpp
 * \brief convolution.cpp / aclnn_convolution.cpp / convolution_util.cpp 内部防御分支白盒补测。
 *
 * 背景：以下分支经 aclnnConvolution 公共接口在 UT 桩环境下不可达——
 *   - conv3d 转置 V2 支持性判断：dtype 会被 GetUpperFloatDataType/CommonPreProcess 的 Cast 统一，
 *     且 ConvTransposed3dImpl::PreProcess 会先做 inputDtype == outputDtype 校验；conv3d 的 padding
 *     长度受 DimChecker::CheckParameterSizes 约束为 3，5D kernel 下 pad 下标无法越界；aclnn 入口对
 *     DT_FLOAT/白名单场景短路，IsSupportConv3DToConv3DV2 守卫与平台约束使 SoC 分支无法走公共流程；
 *   - L0FuncWarperByOpType 的“未注册 functionType”分支：所有调用点 PreProcess 都会先无条件
 *     REG_L0_FUNCTION_BY_OPTYPE(l0Functions, Conv2dV2NCHW, "Conv2DV2")，映射必然命中；
 *   - CheckConv2dWithWeightFZ 的 FRACTAL_Z 权重分支、IsSupportConvTranspose1DToBmm 的 weight L 维
 *     非 1 分支、Conv3dImpl::NeedTransposeWeightToDHWCN 的 kernel 过小分支：公共流程更早的约束会先返回；
 *   - convolution_util.cpp 的 CheckDmaLimits/GetL1Size、CheckDisContinuousStride rank 失配、
 *     Conv2DSplitWInfo::CheckLoadL1InSplitW hw 模式超限分支同理，公共接口传参无法构造。
 *
 * 因此沿用本仓既有做法（test_aclnn_quant_convolution_l0.cpp 直接 include 被测源文件以获得
 * internal linkage 接口，同 matmul fallback UT 做法）：直接 include 被测源文件调用内部接口。
 * l0op 依赖用 common/stub/op_api/op_api_stub.cpp 提供并置于 hidden 可见性，日志弱依赖提供本 TU
 * 可见的空实现，不改变正式库在其它用例中的符号解析行为。覆盖率按源文件路径归并，CI 增量口径可识别。
 */

// 与生产侧编译宏保持一致：OP_LOG_LIBOPAPI_ONLY 使 op_common/log/log.h 不再以
// “opName 首参”风格重定义 OP_LOGD，避免与被包含源文件使用的 “format 首参”风格冲突
#define OP_LOG_LIBOPAPI_ONLY

// 与生产侧保持一致的 opdev 日志头（走构建 include 路径解析：CANN 头 / CANN_3RD_LIB_PATH），
// 不使用仓内相对路径，避免依赖本地 third_party 子模块布局
#include "opdev/op_log.h"

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <vector>

#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

// 框架头需先于源文件包含；白盒用例直接包含被测源文件以获得 internal linkage 的静态接口。
// 包含顺序：util -> aclnn -> convolution，避免 l0op 与 aclnn 匿名 namespace 的同名常量在
// aclnn 源文件编译期产生二义性。
#include "../../../op_host/op_api/convolution_util.cpp"
// 本 TU 是白盒副本：重命名 aclnn 公共入口符号，避免同名强符号抢占正式库实现，从而改变其它
// 既有用例的符号解析路径。这些入口本用例不调用，仅需保证被测源文件内部逻辑可见。
#define aclnnConvolutionGetWorkspaceSize conv_internal_cover_aclnnConvolutionGetWorkspaceSize
#define aclnnConvTbcGetWorkspaceSize conv_internal_cover_aclnnConvTbcGetWorkspaceSize
#define aclnnConvolution conv_internal_cover_aclnnConvolution
#define aclnnConvTbc conv_internal_cover_aclnnConvTbc
#define aclnnConvDepthwise2dGetWorkspaceSize conv_internal_cover_aclnnConvDepthwise2dGetWorkspaceSize
#define aclnnConvDepthwise2d conv_internal_cover_aclnnConvDepthwise2d
#include "../../../op_host/op_api/aclnn_convolution.cpp"
#undef aclnnConvolutionGetWorkspaceSize
#undef aclnnConvTbcGetWorkspaceSize
#undef aclnnConvolution
#undef aclnnConvTbc
#undef aclnnConvDepthwise2dGetWorkspaceSize
#undef aclnnConvDepthwise2d
#include "../../../op_host/op_api/convolution.cpp"

// l0op 依赖桩：主 UT 的 cases_obj 内已有既有用例提供了部分 l0op 桩符号，这里只对本 TU 仍需要的
// 少数符号补 weak+hidden 桩（不参与符号竞争、不导出，不改变正式库行为）。
#pragma GCC visibility push(hidden)
namespace l0op {
#define CONV_INTERNAL_COVER_WEAK_STUB __attribute__((weak, visibility("hidden")))

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* BroadcastTo(const aclTensor* input, const aclIntArray* shape,
                                                           aclOpExecutor* executor)
{
    (void)shape;
    (void)executor;
    return input;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* UnsqueezeNd(const aclTensor* input, const aclIntArray* dim,
                                                           aclOpExecutor* executor)
{
    (void)dim;
    (void)executor;
    return input;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* SqueezeNd(const aclTensor* input, const aclIntArray* dim,
                                                         aclOpExecutor* executor)
{
    (void)dim;
    (void)executor;
    return input;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* Add(const aclTensor* self, const aclTensor* other,
                                                   aclOpExecutor* executor)
{
    (void)other;
    (void)executor;
    return self;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* PadV3(const aclTensor* input, const aclTensor* paddings,
                                                     const aclTensor* constantValues, const std::string& mode,
                                                     bool paddingsContiguous, aclOpExecutor* executor)
{
    (void)paddings;
    (void)constantValues;
    (void)mode;
    (void)paddingsContiguous;
    (void)executor;
    return input;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* Conv3DBackpropInputFp162Fp16(
    const aclTensor* input, const aclTensor* weight, const aclTensor* outBackprop, const aclIntArray* stride,
    const aclIntArray* padding, const aclIntArray* dilation, int groups, aclOpExecutor* executor,
    AdaptParam* adptParams)
{
    (void)weight;
    (void)outBackprop;
    (void)stride;
    (void)padding;
    (void)dilation;
    (void)groups;
    (void)executor;
    (void)adptParams;
    return input;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* Conv3DBackpropInputFp322Fp32(
    const aclTensor* input, const aclTensor* weight, const aclTensor* outBackprop, const aclIntArray* stride,
    const aclIntArray* padding, const aclIntArray* dilation, int groups, aclOpExecutor* executor,
    AdaptParam* adptParams)
{
    (void)weight;
    (void)outBackprop;
    (void)stride;
    (void)padding;
    (void)dilation;
    (void)groups;
    (void)executor;
    (void)adptParams;
    return input;
}

CONV_INTERNAL_COVER_WEAK_STUB const aclTensor* Conv3DBackpropInputBf162Bf16(
    const aclTensor* input, const aclTensor* weight, const aclTensor* outBackprop, const aclIntArray* stride,
    const aclIntArray* padding, const aclIntArray* dilation, int groups, aclOpExecutor* executor,
    AdaptParam* adptParams)
{
    (void)weight;
    (void)outBackprop;
    (void)stride;
    (void)padding;
    (void)dilation;
    (void)groups;
    (void)executor;
    (void)adptParams;
    return input;
}

#undef CONV_INTERNAL_COVER_WEAK_STUB
} // namespace l0op

namespace Ops {
namespace NN {
// aclnn_convolution.cpp 的 batch-matmul 分支依赖 matmul 公共 op_api 的内部符号，这里补 weak 桩
__attribute__((weak, visibility("hidden"))) const aclTensor* ExecBatchMatmulOpWithBiasAndAttrs(
    const aclTensor* self, const aclTensor* mat2, const aclTensor* bias, const aclTensor* out, bool adjX1, bool adjX2,
    int8_t cubeMathType, aclOpExecutor* executor, bool isBaddbmm)
{
    (void)self;
    (void)mat2;
    (void)bias;
    (void)adjX1;
    (void)adjX2;
    (void)cubeMathType;
    (void)executor;
    (void)isBaddbmm;
    return out;
}
} // namespace NN
} // namespace Ops

// 主 UT 链接行不含 unified_dlog，这里提供本 TU 可见的日志空实现（仅覆盖本 TU 的日志调用）。
// noinline + volatile 副作用：防止 -O2 把返回常量 0 的 CheckLogLevel* 内联后，把目标行上的
// OP_LOGD/OP_LOGW 语句整段优化掉，导致行计数缺失。
volatile int g_conv_internal_cover_log_sink = 0;

__attribute__((noinline)) void DlogRecordInner(int32_t moduleId, int32_t level, const char* fmt, ...)
{
    g_conv_internal_cover_log_sink = moduleId + level + (fmt == nullptr ? 0 : 1);
}

__attribute__((noinline)) int32_t CheckLogLevelInner(int32_t moduleId, int32_t level)
{
    g_conv_internal_cover_log_sink = moduleId + level;
    return 1;
}

__attribute__((noinline)) void ReportErrorMessageInner(const std::string& code, const char* fmt, ...)
{
    g_conv_internal_cover_log_sink = static_cast<int>(code.size()) + (fmt == nullptr ? 0 : 1);
}

extern "C" __attribute__((noinline)) void DlogRecord(int32_t moduleId, int32_t level, const char* fmt, ...)
{
    g_conv_internal_cover_log_sink = moduleId + level + (fmt == nullptr ? 0 : 1);
}

extern "C" __attribute__((noinline)) int32_t CheckLogLevel(int32_t moduleId, int32_t level)
{
    g_conv_internal_cover_log_sink = moduleId + level;
    return 1;
}
#pragma GCC visibility pop

using namespace op;
using namespace std;

namespace {
using l0op::Conv3DTransPoseV2Prarams;

auto MakeNcdhwTensor(const vector<int64_t>& shape, aclDataType dtype)
{
    return TensorDesc(shape, dtype, ACL_FORMAT_NCDHW).ToAclType();
}

auto MakeIntArray(const vector<int64_t>& values) { return IntArrayDesc(values).ToAclType(); }

Conv3DTransPoseV2Prarams MakeV2Params(const aclTensor* input, const aclTensor* weight, const aclTensor* output,
                                      const aclIntArray* stride, const aclIntArray* padding,
                                      const aclIntArray* dilation, const aclIntArray* outputPadding)
{
    return Conv3DTransPoseV2Prarams{input, weight, output, stride, padding, dilation, outputPadding, 1};
}
} // namespace

class convolution_internal_cover_test : public testing::Test {
public:
    void SetUp() override {}
    void TearDown() override {}
};

// [convolution.cpp:380] outputPadding > 0 且 input/weight/output 不是同一组 fp16 或 bf16 dtype 时拒绝
TEST_F(convolution_internal_cover_test, v2_output_pad_rejects_non_fp16_bf16_dtype)
{
    auto input = MakeNcdhwTensor({1, 8, 6, 6, 6}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({8, 8, 2, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 13, 13, 13}, ACL_FLOAT);
    auto stride = MakeIntArray({2, 2, 2});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({1, 1, 1});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::CheckV2OutputPad(params));
}

// [convolution.cpp:418,420] padding 下标 + D_DIM_NCDHW_INDEX 越界（padding 长度 4，5D kernel）
TEST_F(convolution_internal_cover_test, v2_functionality_rejects_pad_index_out_of_kernel_rank)
{
    auto input = MakeNcdhwTensor({1, 4, 4, 4, 4}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({4, 8, 2, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 5, 5, 5}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({0, 0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({0, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::CheckV2Functionality(params));
}

// [convolution.cpp:423] pad >= kernel 时拒绝走 V2（D 维 pad 1 >= kernel_d 1，H/W 维保持合法）
TEST_F(convolution_internal_cover_test, v2_functionality_rejects_pad_ge_kernel)
{
    auto input = MakeNcdhwTensor({1, 4, 4, 4, 4}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({4, 8, 1, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 2, 5, 5}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({1, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({0, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::CheckV2Functionality(params));
}

// [aclnn_convolution.cpp:2364-2369] CheckParamsEmpty 依次执行三处 bias 校验（bool 语义）
TEST_F(convolution_internal_cover_test, check_params_empty_runs_bias_checks)
{
    auto output = TensorDesc({2, 8, 5}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto bias = TensorDesc({5}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    // bias 长度需等于 output 的 L 维（shape[2]），三处校验依次通过
    EXPECT_EQ(CheckParamsEmpty("ConvTbc", output.get(), bias.get()), ACLNN_SUCCESS);
}

// [convolution.cpp:412-417] weight 维度数不足（3 维，无法访问 H 维）时拒绝走 V2
TEST_F(convolution_internal_cover_test, v2_functionality_rejects_insufficient_weight_rank)
{
    auto input = MakeNcdhwTensor({1, 4, 4, 4, 4}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({4, 8, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 5, 5, 5}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({0, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::CheckV2Functionality(params));
}

// [convolution.cpp:440-445] output 维度数不足（3 维，无法访问 H 维）时拒绝走 V2
TEST_F(convolution_internal_cover_test, v2_functionality_rejects_insufficient_output_rank)
{
    auto input = MakeNcdhwTensor({1, 4, 4, 4, 4}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({4, 8, 2, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 2}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({0, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::CheckV2Functionality(params));
}

// [convolution.cpp:437] D 维 mod 条件不满足（余数 > pad_d）时拒绝走 V2：stride_d=2、outPad_d=1、pad_d=0
TEST_F(convolution_internal_cover_test, v2_functionality_rejects_d_mod_stride_gt_pad)
{
    auto input = MakeNcdhwTensor({1, 4, 4, 4, 4}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({4, 8, 3, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 10, 5, 5}, ACL_FLOAT16);
    auto stride = MakeIntArray({2, 1, 1});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({1, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::CheckV2Functionality(params));
}

// [convolution.cpp:485,486] 输入原始 format 非 NCDHW 时拒绝走 V2
TEST_F(convolution_internal_cover_test, is_conv3d_transpose_use_v2_rejects_non_ncdhw_input)
{
    auto input = TensorDesc({1, 6, 6, 6, 4}, ACL_FLOAT16, ACL_FORMAT_NDHWC).ToAclType();
    auto weight = MakeNcdhwTensor({4, 8, 2, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 6, 6, 6}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({0, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::IsConv3DTransposeUseV2(params));
}

// [convolution.cpp:517] 910B 上 l1SizeLimit 超过 4096 时拒绝走 V2
TEST_F(convolution_internal_cover_test, is_conv3d_transpose_use_v2_rejects_l1_size_over_limit)
{
    SocVersionManager platform(SocVersion::ASCEND910B);
    auto input = MakeNcdhwTensor({1, 4, 4, 4, 2048}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({4, 8, 2, 2, 2}, ACL_FLOAT16);
    auto output = MakeNcdhwTensor({1, 8, 5, 5, 2049}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    auto outputPadding = MakeIntArray({0, 0, 0});
    auto params = MakeV2Params(input.get(), weight.get(), output.get(), stride.get(), padding.get(), dilation.get(),
                               outputPadding.get());
    EXPECT_FALSE(l0op::IsConv3DTransposeUseV2(params));
}

// [convolution.cpp:849] L0 输出 viewShape 维度数不是 5 时报内部错误
TEST_F(convolution_internal_cover_test, reset_storage_shape_rejects_non_5d_output)
{
    auto input = MakeNcdhwTensor({1, 4, 8, 8, 8}, ACL_FLOAT16);
    auto output = TensorDesc({1, 4, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW).ToAclType();
    aclTensor* outputPtr = output.get();
    EXPECT_EQ(l0op::ResetStorageShape(input.get(), outputPtr), ACLNN_ERR_INNER);
}

// [convolution.cpp:866,867] 当前 SoC 不支持 conv3d 转 conv3dv2 时报参数错误
TEST_F(convolution_internal_cover_test, conv3dv2_with_flag_rejects_unsupported_soc_version)
{
    SocVersionManager platform(SocVersion::ASCEND310P);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = MakeNcdhwTensor({1, 16, 8, 8, 8}, ACL_FLOAT16);
    auto weight = MakeNcdhwTensor({16, 16, 3, 3, 3}, ACL_FLOAT16);
    auto stride = MakeIntArray({1, 1, 1});
    auto padding = MakeIntArray({0, 0, 0});
    auto dilation = MakeIntArray({1, 1, 1});
    aclTensor* output = nullptr;
    EXPECT_EQ(l0op::Conv3dv2WithFlag(input.get(), weight.get(), nullptr, nullptr, nullptr, stride.get(), padding.get(),
                                     dilation.get(), 1, false, output, executor.get()),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(output, nullptr);
}

// [aclnn_convolution.cpp:196] L0 注册表中找不到 functionType 时报运行时错误
TEST_F(convolution_internal_cover_test, l0_func_warper_by_op_type_reports_missing_function)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{0, 0}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    std::map<std::string, L0FUNCTION> l0Functions;
    EXPECT_EQ(op::L0FuncWarperByOpType(l0Functions, "NotRegisteredOpType", input.get(), weight.get(), nullptr,
                                       DataType::DT_FLOAT16, stride.get(), padding.get(), dilation.get(), false, 1,
                                       false, executor.get()),
              nullptr);
}

// [aclnn_convolution.cpp:3863,3864] FRACTAL_Z 权重在非 310P 平台被拒
TEST_F(convolution_internal_cover_test, check_conv2d_with_weight_fz_rejects_non_310p_soc)
{
    SocVersionManager platform(SocVersion::ASCEND910B);
    auto input = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_Z).ToAclType();
    EXPECT_EQ(CheckConv2dWithWeightFZ("ut_entity", input.get(), weight.get()), ACLNN_ERR_PARAM_INVALID);
}

// [aclnn_convolution.cpp:4050] ConvTranspose1D 的 weight L 维 != 1 且带 bias 时不转 BMM
TEST_F(convolution_internal_cover_test, is_support_conv_transpose_1d_to_bmm_rejects_non_unit_weight_l)
{
    NpuArchManager arch(NpuArch::DAV_3510);
    auto input = TensorDesc({2, 16, 32}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto weight = TensorDesc({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto bias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto output = TensorDesc({2, 16, 34}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{0}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1}).ToAclType();
    auto outputPadding = IntArrayDesc(std::vector<int64_t>{0}).ToAclType();
    ConvParams params{
        input.get(), weight.get(), bias.get(), stride.get(), padding.get(), dilation.get(), true, outputPadding.get(),
        1,           output.get(), 0,          nullptr,      nullptr};
    ConvEngine engine(params);
    EXPECT_FALSE(IsSupportConvTranspose1DToBmm(engine));
}

// [aclnn_convolution.cpp:4843] Conv3d 权重转 DHWCN 的条件不满足（kernel 过小 / numel 不足）
TEST_F(convolution_internal_cover_test, conv3d_need_transpose_weight_to_dhwcn_rejects_small_weight)
{
    NpuArchManager arch(NpuArch::DAV_3510);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = TensorDesc({1, 16, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight = TensorDesc({16, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto output = TensorDesc({1, 16, 7, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{0, 0, 0}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto outputPadding = IntArrayDesc(std::vector<int64_t>{0, 0, 0}).ToAclType();
    AclnnConvolution::Conv3dImpl impl(input.get(), weight.get(), nullptr, stride.get(), padding.get(), dilation.get(),
                                      false, outputPadding.get(), 1, output.get(), false, 0, executor.get(), "ut");
    impl.opInfo.inputDtype = DataType::DT_FLOAT16;
    impl.opInfo.weightDtype = DataType::DT_FLOAT16;
    EXPECT_FALSE(impl.NeedTransposeWeightToDHWCN());
}

// [convolution_util.cpp:691] GetL1Size 在 platformInfo 为 nullptr 时告警返回（并顺带覆盖 CheckDmaLimits 调用点）
TEST_F(convolution_internal_cover_test, get_l1_size_logs_when_platform_info_null)
{
    ConvolutionUtil::GetL1Size();
    auto input = TensorDesc({1, 16, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    (void)ConvolutionUtil::CheckDmaLimits(input.get(), weight.get(), stride.get(), padding.get(), dilation.get(),
                                          nullptr);
}

// [convolution_util.cpp:397] tensor rank 小于预期 dims 时跳过非连续 stride 优化
TEST_F(convolution_internal_cover_test, check_discontinuous_stride_rejects_rank_mismatch)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto tensor = executor->AllocTensor(DataType::DT_FLOAT16, Format::FORMAT_NCHW, Format::FORMAT_NCHW);
    ASSERT_NE(tensor, nullptr);
    std::vector<int64_t> newStrides = {16, 1, 512, 16};
    EXPECT_FALSE(ConvolutionUtil::CheckDisContinuousStride(tensor, newStrides, 4));
}

// [convolution_util.cpp:277] load3d hw 模式最小切分超过 910B 的 L1 buffer
TEST_F(convolution_internal_cover_test, split_w_l1_hw_mode_rejects_oversize)
{
    SocVersionManager platform(SocVersion::ASCEND910B);
    ConvolutionUtil::Conv2DSplitWInfo splitWInfo;
    auto input = TensorDesc({1, 16, 2048, 2048}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 128, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto output = TensorDesc({1, 16, 16, 2048}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{16, 16}).ToAclType();
    splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), padding.get(), dilation.get());
    ConvolutionUtil::ConvolutionOpInfo opInfo{};
    opInfo.inputDtype = DataType::DT_FLOAT16;
    opInfo.weightDtype = DataType::DT_FLOAT16;
    EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
}
