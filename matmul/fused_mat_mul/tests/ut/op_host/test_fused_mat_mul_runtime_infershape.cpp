/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <tuple>
#include <algorithm>
#include <cstdint>

#include "base/err_mgr.h"
#include "test_case_infershape.h"
#include "error_util.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/storage_format.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "../../../../common/tests/ut/npu_arch_mock.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "acl/acl.h"

using namespace std;
using namespace ge;
using namespace op;

template <typename T>
std::string DebugString(const std::vector<T>& v)
{
    std::ostringstream oss;
    oss << "[";
    if (v.size() > 0) {
        for (size_t i = 0; i < v.size() - 1; ++i) {
            oss << v[i] << ", ";
        }
        oss << v[v.size() - 1];
    }
    oss << "]";
    return oss.str();
}

bool IsUnknownRankShape(const std::vector<int64_t>& shape_vec)
{
    if (shape_vec.size() == 1 && shape_vec[0] == -2) {
        return true;
    }
    return false;
}

bool IsUnKnownShape(const std::vector<int64_t>& shape_vec)
{
    auto found = find(shape_vec.begin(), shape_vec.end(), -1);
    return found != shape_vec.end();
}

bool IsUnknown(const std::vector<int64_t>& shape_vec)
{
    return (IsUnKnownShape(shape_vec) || IsUnknownRankShape(shape_vec));
}

gert::KernelRunContextHolder CreateFusedMatMulHolder(gert::StorageShape& shape_x1, gert::StorageShape& shape_x2,
                                                     gert::StorageShape& shape_bias, gert::StorageShape& shape_x3,
                                                     gert::StorageShape& shape_y, ge::DataType x1Dtype,
                                                     ge::DataType x2Dtype, ge::DataType biasDtype, ge::DataType x3Dtype,
                                                     const bool& transpose_x1, const bool& transpose_x2,
                                                     const bool& enable_hf32, const std::string& fused_op_type)
{
    gert::KernelRunContextHolder holder;

    holder = gert::InferShapeContextFaker()
                 .NodeIoNum(4, 1)
                 .IrInstanceNum({1, 1, 1, 1})
                 .InputShapes({&shape_x1, &shape_x2, &shape_bias, &shape_x3})
                 .NodeInputTd(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, x2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(2, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(3, x3Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .OutputShapes({&shape_y})
                 .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transpose_x1)},
                             {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transpose_x2)},
                             {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(enable_hf32)},
                             {"fused_op_type", Ops::NN::AnyValue::CreateFrom<std::string>(fused_op_type)},
                             {"inner_precise", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                 .Build();
    return holder;
}

void OperateFused(FusedMatMul& op, gert::KernelRunContextHolder& holder, bool expected_result)
{
    auto verify_ret = op.VerifyAllAttr(true);
    if (expected_result) {
        EXPECT_EQ(verify_ret, ge::GRAPH_SUCCESS);
    } else if (verify_ret == ge::GRAPH_FAILED) {
        return;
    }

    auto func_infer_shape = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape;

    auto ret = func_infer_shape(holder.GetContext<gert::InferShapeContext>());
    if (expected_result) {
        EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    } else {
        EXPECT_EQ(ret, ge::GRAPH_FAILED);
    }
}

void CheckContext(gert::KernelRunContextHolder& holder, const RES_TUPLE& expected)
{
    auto shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(Ops::Base::ToString(*shape), DebugString(get<0>(expected)));
}

// 覆盖 fused_mat_mul_infershape GetNullNames 空项分支: 输入 x2 缺失时报空项名称
TEST(FusedMatMulInfershapeNullCheck, MissingX2Input)
{
    gert::StorageShape shape_x1 = {{2, 3}, {2, 3}};
    gert::StorageShape shape_y = {{}, {}};
    // 仅声明 1 个输入: shape_x2 为空指针
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape_x1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputShapes({&shape_y})
                      .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"fused_op_type", Ops::NN::AnyValue::CreateFrom<std::string>("relu")},
                                  {"inner_precise", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .Build();
    auto func_infer_shape = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape;
    EXPECT_EQ(func_infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 覆盖 fused_mat_mul_infershape GetNullNames 逗号分支(L63): 零输入, x1/x2同时为空
TEST(FusedMatMulInfershapeNullCheck, ZeroInput_MultiNull)
{
    gert::StorageShape shape_y = {{}, {}};
    // 声明 0 个输入: shape_x1 和 shape_x2 均为空指针, 触发逗号拼接
    std::vector<gert::StorageShape*> noInputs;
    std::vector<uint32_t> noInstances;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(0, 1)
                      .IrInstanceNum(noInstances)
                      .InputShapes(noInputs)
                      .OutputShapes({&shape_y})
                      .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"fused_op_type", Ops::NN::AnyValue::CreateFrom<std::string>("relu")},
                                  {"inner_precise", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .Build();
    auto func_infer_shape = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape;
    EXPECT_EQ(func_infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

class FusedMatMulRuntimeProtoTest : public testing::TestWithParam<CASE_TUPLE> {
public:
    FusedMatMulRuntimeProtoTest() {}
    static void SetUpTestSuite() { setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true); }
    static void TearDownTestSuite() { unsetenv("ASCEND_GLOBAL_LOG_LEVEL"); }
};

TEST_P(FusedMatMulRuntimeProtoTest, General)
{
    OP_TUPLE tuple_x1 = get<0>(GetParam());
    OP_TUPLE tuple_x2 = get<1>(GetParam());
    OP_TUPLE tuple_bias = get<2>(GetParam());
    OP_TUPLE tuple_x3 = get<3>(GetParam());

    auto vec_shape_x1 = get<0>(tuple_x1);
    auto vec_shape_x2 = get<0>(tuple_x2);
    auto vec_shape_bias = get<0>(tuple_bias);
    auto vec_shape_x3 = get<0>(tuple_x3);
    if (IsUnknown(vec_shape_x1) || IsUnknown(vec_shape_x2) || IsUnknown(vec_shape_bias) || IsUnknown(vec_shape_x3)) {
        // NOTE not support dynamic yet
        return;
    }

    auto shape_x1 = CreateStorageShape(vec_shape_x1);
    auto shape_x2 = CreateStorageShape(vec_shape_x2);
    auto shape_bias = CreateStorageShape(vec_shape_bias);
    auto shape_x3 = CreateStorageShape(vec_shape_x3);
    auto shape_y = CreateStorageShape({});

    auto holder = CreateFusedMatMulHolder(shape_x1, shape_x2, shape_bias, shape_x3, shape_y, get<1>(tuple_x1),
                                          get<1>(tuple_x2), get<1>(tuple_bias), get<1>(tuple_x3), get<4>(GetParam()),
                                          get<5>(GetParam()), get<6>(GetParam()), get<7>(GetParam()));
    auto op = CreateFusedMatmulOp(std::get<0>(GetParam()), std::get<1>(GetParam()), std::get<2>(GetParam()),
                                  std::get<3>(GetParam()), std::get<4>(GetParam()), std::get<5>(GetParam()),
                                  std::get<6>(GetParam()), std::get<7>(GetParam()));

    auto result_tuple = get<8>(GetParam());
    auto expected_result = get<3>(result_tuple);

    OperateFused(op, holder, expected_result);

    if (expected_result) {
        CheckContext(holder, result_tuple);
    }
}

INSTANTIATE_TEST_CASE_P(FusedMatMul, FusedMatMulRuntimeProtoTest, testing::ValuesIn(testcase_fusedmatmul_runtime));

namespace {
class FusedMatMulErrorReportTest : public testing::Test {
protected:
    void SetUp() override
    {
        savedContext_ = error_message::GetErrMgrContext();
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    void TearDown() override
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    void CheckBatchBroadcast(int64_t x2Batch, ge::graphStatus expected)
    {
        gert::StorageShape x1 = {{2, 32, 64}, {2, 32, 64}};
        gert::StorageShape x2 = {{x2Batch, 64, 128}, {x2Batch, 64, 128}};
        gert::StorageShape bias = {{}, {}};
        gert::StorageShape x3 = {{}, {}};
        gert::StorageShape output = {{}, {}};
        auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, output, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                              ge::DT_FLOAT16, false, false, false, "relu");
        auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape;
        ASSERT_EQ(inferShape(holder.GetContext<gert::InferShapeContext>()), expected);
        const auto errors = error_message::GetErrMgrRawErrorMessages();
        if (expected == ge::GRAPH_SUCCESS) {
            EXPECT_TRUE(errors.empty());
            EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
                      "[2, 32, 128]");
            return;
        }
        ASSERT_EQ(errors.size(), 1U);
        ASSERT_NE(errors[0].error_id, nullptr);
        EXPECT_STREQ(errors[0].error_id.get(), "EZ1001");
        ASSERT_EQ(errors[0].args_key.size(), 1U);
        ASSERT_EQ(errors[0].args_value.size(), 1U);
        EXPECT_STREQ(errors[0].args_key[0].get(), "message");
        ASSERT_NE(errors[0].args_value[0], nullptr);
        const std::string message = errors[0].args_value[0].get();
        EXPECT_NE(message.find("(2)"), std::string::npos);
        EXPECT_NE(message.find("(3)"), std::string::npos);
        EXPECT_NE(message.find("must be equal"), std::string::npos);
    }

private:
    error_message::ErrorManagerContext savedContext_;
};

TEST_F(FusedMatMulErrorReportTest, InvalidBatchBroadcastReportsOneParameterError)
{
    CheckBatchBroadcast(3, ge::GRAPH_FAILED);
}

TEST_F(FusedMatMulErrorReportTest, ValidBatchBroadcastDoesNotReportError) { CheckBatchBroadcast(1, ge::GRAPH_SUCCESS); }
} // namespace

static void CheckDynamicShape(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                              const std::vector<int64_t>& biasDims, const std::vector<int64_t>& x3Dims,
                              const std::string& opType, ge::graphStatus status,
                              const std::vector<int64_t>& expected = {})
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto x1 = CreateStorageShape(a);
    auto x2 = CreateStorageShape(b);
    auto bias = CreateStorageShape(biasDims);
    auto x3 = CreateStorageShape(x3Dims);
    auto y = CreateStorageShape({});
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, opType);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), status);
    if (status == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(*context->GetOutputShape(0), CreateShape(expected));
    }
}

TEST(FusedMatMulInferShapeDynamicRank, UnknownRankInputs)
{
    CheckDynamicShape({-2}, {32, 64}, {}, {}, "relu", ge::GRAPH_SUCCESS, {-2});
    CheckDynamicShape({4, 32}, {-2}, {}, {}, "relu", ge::GRAPH_SUCCESS, {-2});
    CheckDynamicShape({2, 32, 64}, {2, 64, 128}, {-2}, {}, "relu", ge::GRAPH_SUCCESS, {2, 32, 128});
    CheckDynamicShape({2, 32, 64}, {2, 64, 128}, {}, {-2}, "add", ge::GRAPH_SUCCESS, {2, 32, 128});
}

TEST(FusedMatMulInferShapeDynamicDim, KAxis)
{
    CheckDynamicShape({4, -1}, {32, 64}, {}, {}, "relu", ge::GRAPH_SUCCESS, {4, 64});
    CheckDynamicShape({4, 32}, {-1, 64}, {}, {}, "relu", ge::GRAPH_SUCCESS, {4, 64});
    CheckDynamicShape({4, -1}, {-1, 64}, {}, {}, "relu", ge::GRAPH_SUCCESS, {4, 64});
    CheckDynamicShape({4, 16}, {32, 64}, {}, {}, "relu", ge::GRAPH_FAILED);
}

TEST(FusedMatMulInferShapeDynamicDim, SigmoidKAxis)
{
    CheckDynamicShape({4, -1}, {32, 64}, {}, {}, "sigmoid", ge::GRAPH_SUCCESS, {4, 64});
    CheckDynamicShape({4, -1}, {0, 64}, {}, {}, "sigmoid", ge::GRAPH_FAILED);
    CheckDynamicShape({4, 0}, {-1, 64}, {}, {}, "sigmoid", ge::GRAPH_FAILED);
}

TEST(FusedMatMulInferShapeDynamicDim, BiasAndX3)
{
    CheckDynamicShape({4, -1}, {-1, -1}, {64}, {}, "relu", ge::GRAPH_SUCCESS, {4, -1});
    CheckDynamicShape({4, 32}, {32, -1}, {1, 64}, {}, "relu", ge::GRAPH_SUCCESS, {4, -1});
    CheckDynamicShape({4, 32}, {32, 64}, {-1}, {}, "relu", ge::GRAPH_SUCCESS, {4, 64});
    CheckDynamicShape({4, 32}, {32, 64}, {1, -1}, {}, "relu", ge::GRAPH_SUCCESS, {4, 64});
    CheckDynamicShape({4, 32}, {32, 64}, {-1, 64}, {}, "relu", ge::GRAPH_FAILED);
    CheckDynamicShape({4, 32}, {32, 64}, {-1, -1}, {}, "relu", ge::GRAPH_FAILED);
    CheckDynamicShape({4, 32}, {32, -1}, {}, {4, 64}, "add", ge::GRAPH_SUCCESS, {4, -1});
    CheckDynamicShape({4, 32}, {32, -1}, {64}, {4, 64}, "add", ge::GRAPH_SUCCESS, {4, -1});
    CheckDynamicShape({2, 4, 32}, {2, 32, 64}, {}, {-1, -1, 64}, "add", ge::GRAPH_SUCCESS, {2, 4, 64});
    CheckDynamicShape({4, 32}, {32, 32}, {64}, {}, "relu", ge::GRAPH_FAILED);
    CheckDynamicShape({4, 32}, {32, -1}, {64}, {4, 128}, "add", ge::GRAPH_FAILED);
    CheckDynamicShape({2, 4, 32}, {2, 32, -1}, {1, 64}, {2, 4, 128}, "add", ge::GRAPH_FAILED);
}

TEST(FusedMatMulInferShape16Cast32, Basic)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape x1 = {{4, 32}, {4, 32}};
    gert::StorageShape x2 = {{32, 64}, {32, 64}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "16cast32");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[4, 64]");
}

TEST(FusedMatMulInferShape16Cast32, TransposeX2)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape x1 = {{4, 32}, {4, 32}};
    gert::StorageShape x2 = {{64, 32}, {64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, true, false, "16cast32");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[4, 64]");
}

TEST(FusedMatMulInferShape16Cast32, MismatchedKFails)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape x1 = {{4, 32}, {4, 32}};
    gert::StorageShape x2 = {{31, 64}, {31, 64}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "16cast32");
    EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ===================== 8-dim FusedMatMul infershape (6 batch axes) =====================

namespace {
void SetFusedMatMulPlatform(int32_t archType, const std::string& socVersion)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 32;
    platformInfo.soc_info.arch_type = archType;
    platformInfo.str_info.short_soc_version = socVersion;
    optiCompilationInfo.soc_version = socVersion;
    fe::PlatformInfoManager::Instance().platform_info_map_[socVersion] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    ops::ut::RegisterNpuArchResource(socVersion, archType);
}
} // namespace

TEST(FusedMatMulInferShape8D, Relu8DSupportedOnDav3510)
{
    SetFusedMatMulPlatform(3510, "Ascend950");
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2, 2, 2, 2, 2, 2, 32, 32]");
}

TEST(FusedMatMulInferShape8D, Relu8DRejectedOn910B)
{
    SetFusedMatMulPlatform(2201, "Ascend910B");
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulInferShape8D, Relu8DRejectedOnDavResv)
{
    SetFusedMatMulPlatform(0xFFFF, "Reserved");
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context), ge::GRAPH_FAILED);
}

TEST(FusedMatMulInferShape8D, Relu8DSupportedOn960DT)
{
    SetFusedMatMulPlatform(9201, "Ascend960DT");
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2, 2, 2, 2, 2, 2, 32, 32]");
}

TEST(FusedMatMulInferShape8D, Relu8DSupportedOn960PR)
{
    SetFusedMatMulPlatform(9202, "Ascend960PR");
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2, 2, 2, 2, 2, 2, 32, 32]");
}

TEST(FusedMatMulInferShape8D, Relu8DSupportedBySocNameWhenArchMissing)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 32;
    platformInfo.str_info.short_soc_version = "Ascend950PR_958b";
    optiCompilationInfo.soc_version = "Ascend950PR_958b";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_958b"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context), ge::GRAPH_SUCCESS);
}

static ge::graphStatus Expected8DByRuntimeSocName()
{
    const char* socName = aclrtGetSocName();
    if (socName != nullptr) {
        const std::string name(socName);
        if (name.find("950") != std::string::npos || name.find("960") != std::string::npos ||
            name.find("3510") != std::string::npos) {
            return ge::GRAPH_SUCCESS;
        }
    }
    return ge::GRAPH_FAILED;
}

TEST(FusedMatMulInferShape8D, Relu8DPolicyFollowsRuntimeSocNameWhenArchUnknown)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 32;
    optiCompilationInfo.soc_version = "UnknownSoc";
    fe::PlatformInfoManager::Instance().platform_info_map_["UnknownSoc"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context),
              Expected8DByRuntimeSocName());
}

TEST(FusedMatMulInferShape8D, Relu8DPolicyFollowsRuntimeSocNameWhenPlatformInfoEmpty)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 32;
    optiCompilationInfo.soc_version = "";
    fe::PlatformInfoManager::Instance().platform_info_map_[""] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    gert::StorageShape x1 = {{2, 2, 2, 2, 2, 2, 32, 64}, {2, 2, 2, 2, 2, 2, 32, 64}};
    gert::StorageShape x2 = {{2, 2, 2, 2, 2, 2, 64, 32}, {2, 2, 2, 2, 2, 2, 64, 32}};
    gert::StorageShape bias = {{}, {}};
    gert::StorageShape x3 = {{}, {}};
    gert::StorageShape y = {{}, {}};
    auto holder = CreateFusedMatMulHolder(x1, x2, bias, x3, y, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, false, false, false, "relu");
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul")->infer_shape(context),
              Expected8DByRuntimeSocName());
}
