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
 * \file test_aclnn_quant_matmul_checker.cpp
 * \brief ND checker contracts and group-size inference; WeightNz API regressions use its existing CSV.
 */

#include <array>
#include <fstream>
#include <memory>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#pragma push_macro("OP_LOG_LIBOPAPI_ONLY")
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "graph/ge_error_codes.h"
#include "../../../../../common/inc/op_host/op_const_def_nn.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_common/op_host/util/op_const_def.h"
#include "opdev/op_log.h"
#include "log/log.h"

// Internal checker symbols are hidden in the API shared library. Compile the real implementation
// under a test-only class name, as in the repository's other API white-box tests.
// Route opbase diagnostics through the SDK API logger already linked by this UT target.
#pragma push_macro("OP_LOGE_LIBOPAPI_REPORT")
#undef OP_LOGE_LIBOPAPI_REPORT
#define OP_LOGE_LIBOPAPI_REPORT(opName, fmt, ...) OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: " fmt, opName, ##__VA_ARGS__)
#define QuantMatmulChecker QuantMatmulCheckerForUT
#include "../../../op_api/quant_matmul_checker.cpp"
#undef QuantMatmulChecker
#pragma pop_macro("OP_LOGE_LIBOPAPI_REPORT")
#pragma pop_macro("OP_LOG_LIBOPAPI_ONLY")

namespace {
struct CheckerTensorParam {
    std::string shape;
    std::string dtype;
};

struct CheckerCase {
    std::string caseName;
    NpuArch arch;
    std::array<CheckerTensorParam, 7> tensors; // x1, x2, x1Scale, x2Scale, x2Offset, bias, out.
    bool transposeX1;
    bool transposeX2;
    int64_t groupSize;
    int64_t interfaceType;
    bool inferGroup;
    aclnnStatus expectRet;
    bool expectInfer;
    int64_t expectGroupSize;
    bool expectNonSymmetric;
};

std::vector<CheckerCase> LoadCheckerCases()
{
    const std::string
        path = ut_str::GetExeDirPath() +
               "../../../../matmul/quant_batch_matmul_v3/tests/ut/op_api/test_aclnn_quant_matmul_checker.csv";
    std::ifstream csv(path);
    if (!csv.is_open()) {
        ADD_FAILURE() << "Cannot open checker cases: " << path;
        return {};
    }
    std::vector<CheckerCase> cases;
    std::string line;
    while (std::getline(csv, line)) {
        line = ut_str::Trim(line);
        if (line.empty() || line[0] == '#' || line.rfind("caseName,", 0) == 0) {
            continue;
        }
        std::vector<std::string> columns;
        ut_str::SplitStr2Vec(line, ",", columns);
        constexpr size_t expectedColumns = 25;
        if (columns.size() != expectedColumns) {
            ADD_FAILURE() << "Expected 25 columns: " << line;
            continue;
        }
        static const std::map<std::string, NpuArch> arches{{"DAV_3510", Ops::Base::DAV_3510},
                                                           {"DAV_9201", NpuArch::DAV_9201},
                                                           {"DAV_9202", NpuArch::DAV_9202},
                                                           {"DAV_2201", NpuArch::DAV_2201},
                                                           {"DAV_2002", NpuArch::DAV_2002}};
        size_t index = 0;
        CheckerCase param{};
        param.caseName = columns[index++];
        param.arch = arches.at(columns[index++]);
        for (auto& tensor : param.tensors) {
            tensor.shape = columns[index++];
            tensor.dtype = columns[index++];
        }
        param.transposeX1 = ut_str::ParseBool(columns[index++]);
        param.transposeX2 = ut_str::ParseBool(columns[index++]);
        param.groupSize = std::stoll(columns[index++]);
        param.interfaceType = std::stoll(columns[index++]);
        param.inferGroup = columns[index++] == "infer";
        param.expectRet = ut_str::ParseAclnnStatus(columns[index++]);
        param.expectInfer = ut_str::ParseBool(columns[index++]);
        param.expectGroupSize = std::stoll(columns[index++]);
        param.expectNonSymmetric = ut_str::ParseBool(columns[index++]);
        cases.push_back(param);
    }
    return cases;
}

using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;

TensorPtr MakeCheckerTensor(const CheckerTensorParam& param)
{
    if (param.shape == "null") {
        return TensorPtr(nullptr, [](aclTensor*) {});
    }
    // The checker consumes metadata only. Construct HIF4 metadata without depending on SDK allocation support.
    const bool isHif4 = param.dtype == "HIFLOAT4" || param.dtype == "HIFLOAT4_SCALE";
    auto tensor = ::TensorDesc(ut_str::ParseInt64Vec(param.shape),
                               isHif4 ? ACL_INT8 : ut_str::ParseAclDataType(param.dtype), ACL_FORMAT_ND)
                      .ToAclType();
    if (isHif4) {
        tensor->SetDataType(param.dtype == "HIFLOAT4" ? Ops::NN::DT_HIFLOAT4 : Ops::NN::DT_HIFLOAT4_SCALE);
    }
    return tensor;
}

class QuantMatmulCheckerTest : public testing::TestWithParam<CheckerCase> {};

// The existing API CSV does not describe scale storage padding, view offsets, or view strides.
aclnnStatus CheckScaleNzMetadata(const std::vector<int64_t>& storage, const std::vector<int64_t>& strides,
                                 int64_t offset, aclFormat weightFormat = ACL_FORMAT_FRACTAL_NZ)
{
    auto x1 = ::TensorDesc({16, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, weightFormat, {}, 0, {8, 8, 16, 32}).ToAclType();
    auto x1Scale = ::TensorDesc({16, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto x2Scale = ::TensorDesc({2, 256, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, strides, offset, storage)
                       .ToAclType();
    auto out = ::TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = (1LL << 32) | (1LL << 16) | 32;
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), x2Scale.get(), nullptr,   nullptr,      nullptr,
                           nullptr,       nullptr,       groupSize, interfaceType};
    op::QuantMatmulCheckerForUT checker({x1.get(), x2.get()}, quant, {false, false}, out.get(), true,
                                        "QuantMatmulCheckerScaleNz");
    checker.Init();
    return checker.CheckParams();
}

TEST(QuantMatmulCheckerScaleNz, CanonicalPackingRequiresSupportedArchitectureAndNzWeight)
{
    {
        op::NpuArchManager archManager(Ops::Base::DAV_3510);
        EXPECT_EQ(CheckScaleNzMetadata({16, 2, 16, 2}, {}, 0), ACLNN_SUCCESS);
        EXPECT_EQ(CheckScaleNzMetadata({16, 2, 16, 2}, {}, 0, ACL_FORMAT_ND), ACLNN_ERR_PARAM_INVALID);
    }
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    EXPECT_EQ(CheckScaleNzMetadata({16, 2, 16, 2}, {}, 0), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerScaleNz, RejectsWrongPaddingOffsetAndNonContiguousScaleView)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    EXPECT_EQ(CheckScaleNzMetadata({15, 2, 16, 2}, {}, 0), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckScaleNzMetadata({16, 2, 16, 2}, {}, 1), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckScaleNzMetadata({16, 2, 16, 2}, {768, 3, 1}, 0), ACLNN_ERR_PARAM_INVALID);
}

// Issue #9622: x2为FRACTAL_NZ且输入为FP8/FP4时，x2Scale为空进入dtype校验失败分支，
// 报错日志需对x2Scale_判空输出"null"，校验函数平稳返回参数非法错误码，
// 修复前该分支直接解引用空的x2Scale_导致SIGSEGV。
TEST(QuantMatmulCheckerScaleNz, NullX2ScaleInFp8NzDtypeBranchReturnsCleanError)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1 = ::TensorDesc({16, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 8, 16, 32}).ToAclType();
    // x1Scale非空且为FLOAT、x2Scale为空：命中CheckWeightNzDtype4Fp8E4M3的报错分支
    auto x1Scale = ::TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto out = ::TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = 0;
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), nullptr, nullptr,   nullptr,      nullptr,
                           nullptr,       nullptr, groupSize, interfaceType};
    const TupleInput inputs{x1.get(), x2.get()};
    op::QuantMatmulCheckerForUT checker(inputs, quant, {false, false}, out.get(), true,
                                        "QuantMatmulCheckerNullX2Scale");
    checker.Init();
    EXPECT_EQ(checker.CheckParams(), ACLNN_ERR_PARAM_INVALID);
}

// 同族场景：FP4(FLOAT4_E2M1) NZ权重且x1Scale/x2Scale均为空，命中CheckWeightNzDtype4Fp4报错分支。
TEST(QuantMatmulCheckerScaleNz, NullX2ScaleInFp4NzDtypeBranchReturnsCleanError)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1 = ::TensorDesc({16, 128}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc({128, 256}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 8, 16, 32}).ToAclType();
    auto out = ::TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = 0;
    const int64_t interfaceType = 5;
    const TupleQuant quant{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, groupSize, interfaceType};
    const TupleInput inputs{x1.get(), x2.get()};
    op::QuantMatmulCheckerForUT checker(inputs, quant, {false, false}, out.get(), true,
                                        "QuantMatmulCheckerNullX2ScaleFp4");
    checker.Init();
    EXPECT_EQ(checker.CheckParams(), ACLNN_ERR_PARAM_INVALID);
}

// 检视补强：x1Scale为E8M0（mx量化）且x2Scale为空时，IsMicroScaling在到达报错日志前解引用
// 空x2Scale_导致SIGSEGV；补齐双判空后应平稳返回参数非法。
TEST(QuantMatmulCheckerScaleNz, NullX2ScaleWithE8M0X1ScaleInFp8NzBranchReturnsCleanError)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1 = ::TensorDesc({16, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 8, 16, 32}).ToAclType();
    // x1Scale非空且为E8M0（mx量化形态）、x2Scale为空：命中IsMicroScaling内x2Scale_解引用点
    auto x1Scale = ::TensorDesc({16, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto out = ::TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = 0;
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), nullptr, nullptr,   nullptr,      nullptr,
                           nullptr,       nullptr, groupSize, interfaceType};
    const TupleInput inputs{x1.get(), x2.get()};
    op::QuantMatmulCheckerForUT checker(inputs, quant, {false, false}, out.get(), true,
                                        "QuantMatmulCheckerE8M0X1ScaleNullX2Scale");
    checker.Init();
    EXPECT_EQ(checker.CheckParams(), ACLNN_ERR_PARAM_INVALID);
}

// 同族场景：FP4 NZ权重 + x1Scale为E8M0 + x2Scale为空，命中CheckWeightNzDtype4Fp4的
// IsMicroScaling调用（修复前该场景在IsMicroScaling内直接崩溃）。
TEST(QuantMatmulCheckerScaleNz, NullX2ScaleWithE8M0X1ScaleInFp4NzBranchReturnsCleanError)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1 = ::TensorDesc({16, 128}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc({128, 256}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 8, 16, 32}).ToAclType();
    auto x1Scale = ::TensorDesc({16, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto out = ::TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = 0;
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), nullptr, nullptr,   nullptr,      nullptr,
                           nullptr,       nullptr, groupSize, interfaceType};
    const TupleInput inputs{x1.get(), x2.get()};
    op::QuantMatmulCheckerForUT checker(inputs, quant, {false, false}, out.get(), true,
                                        "QuantMatmulCheckerE8M0X1ScaleNullX2ScaleFp4");
    checker.Init();
    EXPECT_EQ(checker.CheckParams(), ACLNN_ERR_PARAM_INVALID);
}

aclnnStatus CheckMxWeightNzStorage(const std::vector<int64_t>& storage, int64_t offset = 0)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1 = ::TensorDesc({16, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, offset, storage).ToAclType();
    auto x1Scale = ::TensorDesc({16, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto x2Scale = ::TensorDesc({2, 256, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto out = ::TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = (1LL << 32) | (1LL << 16) | 32;
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), x2Scale.get(), nullptr,   nullptr,      nullptr,
                           nullptr,       nullptr,       groupSize, interfaceType};
    op::QuantMatmulCheckerForUT checker({x1.get(), x2.get()}, quant, {false, false}, out.get(), true,
                                        "QuantMatmulCheckerWeightNz");
    checker.Init();
    return checker.CheckParams();
}

TEST(QuantMatmulCheckerWeightNz, MxValidatesStorageShapePerDim)
{
    EXPECT_EQ(CheckMxWeightNzStorage({8, 8, 16, 32}), ACLNN_SUCCESS);
    EXPECT_EQ(CheckMxWeightNzStorage({8, 8, 16, 64}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckMxWeightNzStorage({8, 8, 8, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckMxWeightNzStorage({9, 8, 16, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckMxWeightNzStorage({8, 7, 16, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckMxWeightNzStorage({8, 8, 16, 32}, 1), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckMxWeightNzStorage({32, 32, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckMxWeightNzStorage({1, 1, 1, 1, 1, 8, 8, 16, 32}), ACLNN_ERR_PARAM_INVALID);
}

struct MxWeightNzStorageCase {
    std::vector<int64_t> x1Shape{16, 128};
    std::vector<int64_t> x2Shape{128, 256};
    std::vector<int64_t> x1ScaleShape{16, 2, 2};
    std::vector<int64_t> x2ScaleShape{2, 256, 2};
    std::vector<int64_t> outShape{16, 256};
    std::vector<int64_t> storage{8, 8, 16, 32};
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t offset = 0;
};

aclnnStatus CheckMxWeightNzStorageCase(const MxWeightNzStorageCase& param)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1 = ::TensorDesc(param.x1Shape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto x2 = ::TensorDesc(param.x2Shape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, param.offset, param.storage)
                  .ToAclType();
    auto x1Scale = ::TensorDesc(param.x1ScaleShape, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto x2Scale = ::TensorDesc(param.x2ScaleShape, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto out = ::TensorDesc(param.outShape, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    const int64_t groupSize = (1LL << 32) | (1LL << 16) | 32;
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), x2Scale.get(), nullptr,   nullptr,      nullptr,
                           nullptr,       nullptr,       groupSize, interfaceType};
    op::QuantMatmulCheckerForUT checker({x1.get(), x2.get()}, quant, {param.transposeX1, param.transposeX2}, out.get(),
                                        true, "QuantMatmulCheckerMxWeightNz");
    checker.Init();
    return checker.CheckParams();
}

TEST(QuantMatmulCheckerWeightNz, MxValidatesStorageShapePerDimWithTranspose)
{
    MxWeightNzStorageCase param;
    param.x2Shape = {256, 128};
    param.x2ScaleShape = {256, 2, 2};
    param.transposeX2 = true;
    param.storage = {4, 16, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_SUCCESS);
    param.storage = {4, 15, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {3, 16, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {4, 16, 8, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {4, 16, 16, 16};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {4, 16, 16, 32};
    param.offset = 1;
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerWeightNz, MxValidatesStorageShapePerDimWithBatch)
{
    MxWeightNzStorageCase param;
    param.x1Shape = {2, 16, 128};
    param.x2Shape = {2, 128, 256};
    param.x1ScaleShape = {2, 16, 2, 2};
    param.x2ScaleShape = {2, 2, 256, 2};
    param.outShape = {2, 16, 256};
    param.storage = {2, 8, 8, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_SUCCESS);
    param.storage = {3, 8, 8, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {8, 8, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {2, 8, 7, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {2, 7, 8, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {2, 8, 8, 8, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {2, 8, 8, 16, 16};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerWeightNz, MxValidatesStorageShapePerDimWithBatchAndTranspose)
{
    MxWeightNzStorageCase param;
    param.x1Shape = {2, 16, 128};
    param.x2Shape = {2, 256, 128};
    param.x1ScaleShape = {2, 16, 2, 2};
    param.x2ScaleShape = {2, 256, 2, 2};
    param.outShape = {2, 16, 256};
    param.transposeX2 = true;
    param.storage = {2, 4, 16, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_SUCCESS);
    param.storage = {2, 3, 16, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {2, 4, 15, 16, 32};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
    param.storage = {2, 4, 16, 16, 16};
    EXPECT_EQ(CheckMxWeightNzStorageCase(param), ACLNN_ERR_PARAM_INVALID);
}

struct Hif4NzCheckerCase {
    std::vector<int64_t> x1Shape{16, 256};
    std::vector<int64_t> x2Shape{256, 32};
    std::vector<int64_t> x2Storage{1, 16, 16, 64};
    std::vector<int64_t> x1ScaleShape{16, 4, 1};
    std::vector<int64_t> x2ScaleShape{4, 32, 1};
    std::vector<int64_t> outShape{16, 32};
    std::vector<int64_t> biasShape;
    aclDataType biasType = ACL_FLOAT;
    ge::DataType x1Dtype = Ops::NN::DT_HIFLOAT4;
    ge::DataType x2Dtype = Ops::NN::DT_HIFLOAT4;
    ge::DataType x1ScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    ge::DataType x2ScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    ge::DataType outDtype = ge::DT_BF16;
    int64_t groupSize = 4295032896LL;
    int64_t x2Offset = 0;
    bool transposeX1 = false;
    bool transposeX2 = false;
    bool x1ScaleNull = false;
    bool x2ScaleNull = false;
};

TensorPtr MakeHif4NzTensor(const std::vector<int64_t>& shape, ge::DataType dtype, aclFormat format,
                           const std::vector<int64_t>& storage = {}, int64_t offset = 0)
{
    aclDataType aclType = ACL_INT8;
    if (dtype == ge::DT_FLOAT) {
        aclType = ACL_FLOAT;
    } else if (dtype == ge::DT_INT32) {
        aclType = ACL_INT32;
    } else if (dtype == ge::DT_FLOAT16) {
        aclType = ACL_FLOAT16;
    } else if (dtype == ge::DT_BF16) {
        aclType = ACL_BF16;
    }
    auto tensor = ::TensorDesc(shape, aclType, format, {}, offset, storage).ToAclType();
    if (dtype == Ops::NN::DT_HIFLOAT4 || dtype == Ops::NN::DT_HIFLOAT4_SCALE) {
        tensor->SetDataType(dtype);
    }
    return tensor;
}

aclnnStatus CheckHif4NzCase(const Hif4NzCheckerCase& param)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    auto x1 = MakeHif4NzTensor(param.x1Shape, param.x1Dtype, ACL_FORMAT_ND);
    auto x2 = MakeHif4NzTensor(param.x2Shape, param.x2Dtype, ACL_FORMAT_FRACTAL_NZ, param.x2Storage, param.x2Offset);
    TensorPtr x1Scale(nullptr, [](aclTensor*) {});
    TensorPtr x2Scale(nullptr, [](aclTensor*) {});
    if (!param.x1ScaleNull) {
        x1Scale = MakeHif4NzTensor(param.x1ScaleShape, param.x1ScaleDtype, ACL_FORMAT_ND);
    }
    if (!param.x2ScaleNull) {
        x2Scale = MakeHif4NzTensor(param.x2ScaleShape, param.x2ScaleDtype, ACL_FORMAT_ND);
    }
    TensorPtr bias(nullptr, [](aclTensor*) {});
    if (!param.biasShape.empty()) {
        bias = ::TensorDesc(param.biasShape, param.biasType, ACL_FORMAT_ND).ToAclType();
    }
    auto out = MakeHif4NzTensor(param.outShape, param.outDtype, ACL_FORMAT_ND);
    const int64_t interfaceType = 5;
    const TupleQuant quant{x1Scale.get(), x2Scale.get(), nullptr,         nullptr,      nullptr,
                           nullptr,       bias.get(),    param.groupSize, interfaceType};
    op::QuantMatmulCheckerForUT checker({x1.get(), x2.get()}, quant, {param.transposeX1, param.transposeX2}, out.get(),
                                        true, "QuantMatmulCheckerHif4Nz");
    checker.Init();
    return checker.CheckParams();
}

TEST(QuantMatmulCheckerHif4Nz, AcceptsValidStorageShapes)
{
    Hif4NzCheckerCase param;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_SUCCESS);

    param.x2Shape = {32, 256};
    param.x2Storage = {4, 2, 16, 64};
    param.x2ScaleShape = {32, 4, 1};
    param.transposeX2 = true;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_SUCCESS);

    Hif4NzCheckerCase batched;
    batched.x1Shape = {2, 16, 256};
    batched.x2Shape = {2, 256, 32};
    batched.x2Storage = {2, 1, 16, 16, 64};
    batched.x1ScaleShape = {2, 16, 4, 1};
    batched.x2ScaleShape = {2, 4, 32, 1};
    batched.outShape = {2, 16, 32};
    EXPECT_EQ(CheckHif4NzCase(batched), ACLNN_SUCCESS);
}

TEST(QuantMatmulCheckerHif4Nz, RejectsInvalidStorageShapes)
{
    Hif4NzCheckerCase param;
    param.x2Storage = {1, 16, 16, 32};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.x2Storage = {1, 16, 8, 64};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.x2Storage = {2, 16, 16, 64};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.x2Storage = {1, 15, 16, 64};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.x2Storage = {16, 16, 64};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.x2Storage = {1, 1, 1, 1, 1, 1, 16, 16, 64};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerHif4Nz, RejectsBatchAndViewDimMismatch)
{
    Hif4NzCheckerCase batched;
    batched.x1Shape = {2, 16, 256};
    batched.x2Shape = {2, 256, 32};
    batched.x1ScaleShape = {2, 16, 4, 1};
    batched.x2ScaleShape = {2, 4, 32, 1};
    batched.outShape = {2, 16, 32};
    batched.x2Storage = {3, 1, 16, 16, 64};
    EXPECT_EQ(CheckHif4NzCase(batched), ACLNN_ERR_PARAM_INVALID);

    batched.x2Storage = {1, 16, 16, 64};
    EXPECT_EQ(CheckHif4NzCase(batched), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerHif4Nz, RejectsNonZeroViewOffset)
{
    Hif4NzCheckerCase param;
    param.x2Offset = 1;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerHif4Nz, AcceptsFloatBias)
{
    Hif4NzCheckerCase param;
    param.biasShape = {32};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_SUCCESS);

    Hif4NzCheckerCase batched;
    batched.x1Shape = {2, 16, 256};
    batched.x2Shape = {2, 256, 32};
    batched.x2Storage = {2, 1, 16, 16, 64};
    batched.x1ScaleShape = {2, 16, 4, 1};
    batched.x2ScaleShape = {2, 4, 32, 1};
    batched.outShape = {2, 16, 32};
    batched.biasShape = {2, 1, 32};
    EXPECT_EQ(CheckHif4NzCase(batched), ACLNN_SUCCESS);
}

TEST(QuantMatmulCheckerHif4Nz, RejectsInvalidBias)
{
    Hif4NzCheckerCase param;
    param.biasShape = {32};
    param.biasType = ACL_INT32;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.biasType = ACL_FLOAT;
    param.biasShape = {1, 32};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.biasShape = {31};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.biasShape = {1, 1, 32};
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerHif4Nz, RejectsWrongScaleOrMixedPair)
{
    Hif4NzCheckerCase param;
    param.x1ScaleDtype = ge::DT_FLOAT;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);

    Hif4NzCheckerCase missingPertoken;
    missingPertoken.x1ScaleNull = true;
    EXPECT_EQ(CheckHif4NzCase(missingPertoken), ACLNN_ERR_PARAM_INVALID);

    Hif4NzCheckerCase missingScale;
    missingScale.x2ScaleNull = true;
    EXPECT_EQ(CheckHif4NzCase(missingScale), ACLNN_ERR_PARAM_INVALID);

    Hif4NzCheckerCase wrongX2Scale;
    wrongX2Scale.x2ScaleDtype = ge::DT_FLOAT;
    EXPECT_EQ(CheckHif4NzCase(wrongX2Scale), ACLNN_ERR_PARAM_INVALID);

    Hif4NzCheckerCase mixedPair;
    mixedPair.x1Dtype = ge::DT_INT8;
    EXPECT_EQ(CheckHif4NzCase(mixedPair), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerHif4Nz, RejectsInvalidGroupSize)
{
    Hif4NzCheckerCase param;
    param.groupSize = 32;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
    param.groupSize = 128LL | (1LL << 16) | (1LL << 32);
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulCheckerHif4Nz, AcceptsFloat16Output)
{
    Hif4NzCheckerCase param;
    param.outDtype = ge::DT_FLOAT16;
    EXPECT_EQ(CheckHif4NzCase(param), ACLNN_SUCCESS);
}

TEST_P(QuantMatmulCheckerTest, ValidatesMetadataAndGroupInference)
{
    const auto& param = GetParam();
    SCOPED_TRACE(param.caseName);
    op::NpuArchManager archManager(param.arch);
    auto x1 = MakeCheckerTensor(param.tensors[0]);
    auto x2 = MakeCheckerTensor(param.tensors[1]);
    auto x1Scale = MakeCheckerTensor(param.tensors[2]);
    auto x2Scale = MakeCheckerTensor(param.tensors[3]);
    auto x2Offset = MakeCheckerTensor(param.tensors[4]);
    auto bias = MakeCheckerTensor(param.tensors[5]);
    auto out = MakeCheckerTensor(param.tensors[6]);
    const TupleInput inputs{x1.get(), x2.get()};
    const TupleQuant quant{x1Scale.get(),   x2Scale.get(),      nullptr, nullptr, x2Offset.get(), nullptr, bias.get(),
                           param.groupSize, param.interfaceType};
    op::QuantMatmulCheckerForUT checker(inputs, quant, {param.transposeX1, param.transposeX2}, out.get(), false,
                                        "QuantMatmulCheckerTest");
    checker.Init();
    if (param.inferGroup) {
        int64_t inferredGroup = param.groupSize;
        EXPECT_EQ(checker.InferGroupSize(inferredGroup), param.expectInfer);
        EXPECT_EQ(inferredGroup, param.expectGroupSize);
    } else {
        EXPECT_EQ(checker.CheckParams(), param.expectRet);
    }
    EXPECT_EQ(checker.IsA4W4PergroupNonSymmetric(), param.expectNonSymmetric);
}

INSTANTIATE_TEST_SUITE_P(QuantBatchMatmulV3, QuantMatmulCheckerTest, testing::ValuesIn(LoadCheckerCases()),
                         [](const testing::TestParamInfo<CheckerCase>& info) { return info.param.caseName; });
} // namespace
