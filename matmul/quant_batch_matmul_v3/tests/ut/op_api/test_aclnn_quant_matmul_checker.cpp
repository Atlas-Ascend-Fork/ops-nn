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
#include <limits>
#include <memory>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#pragma push_macro("OP_LOG_LIBOPAPI_ONLY")
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "graph/ge_error_codes.h"
#include "../../../../../common/inc/op_host/op_const_def_nn.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "../../../op_api/aclnn_quant_matmul_v4.h"
#include "op_common/op_host/util/op_const_def.h"
#include "opdev/op_log.h"
#include "log/log.h"

// Internal checker symbols are hidden in the API shared library. Compile the real implementation
// under a test-only class name, as in the repository's other API white-box tests.
// Route opbase diagnostics through the SDK API logger already linked by this UT target.
#pragma push_macro("OP_LOGE_LIBOPAPI_REPORT")
#undef OP_LOGE_LIBOPAPI_REPORT
#define OP_LOGE_LIBOPAPI_REPORT(opName, fmt, ...) OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: " fmt, opName, ##__VA_ARGS__)
#include "matmul/common/op_host/op_api/quant_matmul_util.h"
#define QuantMatmulChecker QuantMatmulCheckerForUT
#include "../../../op_api/quant_matmul_checker.cpp"
#undef QuantMatmulChecker
#pragma pop_macro("OP_LOGE_LIBOPAPI_REPORT")
#pragma pop_macro("OP_LOG_LIBOPAPI_ONLY")

namespace {
// Descriptor invariants cannot be represented safely by the CSV tensor constructor.
TEST(QuantMatmulTensorViewBounds, AcceptsNoncontiguousViewsWithinStorage)
{
    struct ViewCase {
        const char* name;
        op::Shape shape;
        op::Strides strides;
        int64_t offset;
        op::Shape storage;
    };
    const int64_t max = std::numeric_limits<int64_t>::max();
    const ViewCase cases[] = {
        {"transpose", {2, 3}, {1, 2}, 0, {3, 2}},
        {"slice_at_last_element", {2, 3}, {4, 1}, 1, {8}},
        {"step_two", {2, 3}, {6, 2}, 0, {11}},
        {"broadcast", {4, 2, 3}, {0, 3, 1}, 0, {2, 3}},
        {"singleton_stride", {1, 3}, {max, 1}, 0, {3}},
        {"empty_view", {2, 0, 3}, {3, 3, 1}, 7, {0}},
        {"empty_after_large_axes", {max, 2, 0}, {0, 0, 1}, 0, {0}},
        {"scalar", {}, {}, 0, {1}},
    };
    auto tensor = ::TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    for (const auto& item : cases) {
        SCOPED_TRACE(item.name);
        tensor->SetViewShape(item.shape);
        tensor->SetViewStrides(item.strides);
        tensor->SetViewOffset(item.offset);
        tensor->SetStorageShape(item.storage);
        EXPECT_TRUE(Ops::NN::CheckQuantMatmulViewBounds(tensor.get()));
    }
}

TEST(QuantMatmulTensorViewBounds, RejectsInvalidDescriptorsWithoutOverflow)
{
    struct ViewCase {
        const char* name;
        op::Shape shape;
        op::Strides strides;
        int64_t offset;
        op::Shape storage;
    };
    const int64_t max = std::numeric_limits<int64_t>::max();
    const ViewCase cases[] = {
        {"stride_rank", {2, 3}, {1}, 0, {6}},
        {"negative_offset", {2, 3}, {3, 1}, -1, {6}},
        {"offset_at_capacity", {1}, {1}, 6, {6}},
        {"negative_stride", {2, 3}, {-3, 1}, 0, {6}},
        {"negative_view_axis", {2, -3}, {3, 1}, 0, {6}},
        {"negative_storage_axis", {2, 3}, {3, 1}, 0, {2, -3}},
        {"slice_one_past_end", {2, 3}, {4, 1}, 2, {8}},
        {"span_multiply_overflow", {3}, {max}, 0, {max}},
        {"span_add_overflow", {2, 2}, {max / 2, max / 2 + 1}, 0, {max}},
        {"view_product_overflow", {max, 2}, {0, 0}, 0, {1}},
        {"storage_product_overflow", {1}, {1}, 0, {max, 2}},
        {"empty_negative_axis", {0, -1}, {0, 1}, 0, {0}},
        {"empty_negative_stride", {0}, {-1}, 0, {0}},
        {"nonempty_zero_storage", {1}, {1}, 0, {0}},
    };
    auto tensor = ::TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    for (const auto& item : cases) {
        SCOPED_TRACE(item.name);
        tensor->SetViewShape(item.shape);
        tensor->SetViewStrides(item.strides);
        tensor->SetViewOffset(item.offset);
        tensor->SetStorageShape(item.storage);
        EXPECT_FALSE(Ops::NN::CheckQuantMatmulViewBounds(tensor.get()));
    }
}

TEST(QuantMatmulTensorViewBounds, OptionalInputsMayBeNull)
{
    auto valid = ::TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto invalid = ::TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    invalid->SetStorageShape({5});
    EXPECT_TRUE(Ops::NN::CheckQuantMatmulTensorViews("test", {}));
    EXPECT_TRUE(Ops::NN::CheckQuantMatmulTensorViews("test", {{"optional", nullptr}, {"input", valid.get()}}));
    EXPECT_FALSE(Ops::NN::CheckQuantMatmulTensorViews("test", {{"optional", nullptr}, {"input", invalid.get()}}));
}

TEST(QuantMatmulTensorViewBounds, NzBatchStridesMayBeLogicalOrPhysical)
{
    auto tensor = ::TensorDesc({2, 3, 3, 5}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {45, 15, 5, 1}, 0, {2, 3, 1, 1, 16, 32})
                      .ToAclType();
    EXPECT_TRUE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetViewStrides({1536, 512, 5, 1});
    EXPECT_TRUE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetViewStrides({45, 512, 5, 1});
    EXPECT_FALSE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetViewStrides({1536, 512, 5, 1});
    tensor->SetViewOffset(1);
    EXPECT_FALSE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetViewOffset(0);
    tensor->SetStorageShape({2, 4, 1, 1, 16, 32});
    EXPECT_FALSE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetStorageShape({2, 3, 16, 32});
    EXPECT_FALSE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetViewShape({1, 3, 5});
    tensor->SetViewStrides({4096, 5, 1});
    tensor->SetStorageShape({1, 1, 1, 16, 32});
    EXPECT_TRUE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
    tensor->SetViewShape({0, 3, 5});
    tensor->SetStorageShape({0, 1, 1, 16, 32});
    EXPECT_FALSE(Ops::NN::CheckQuantMatmulNzBatchStrides(tensor.get()));
}

TEST(QuantBatchMatmulV4BroadcastBatch, ExpandedOperandAndMxScaleUseSingletonWorkspace)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t batchSize = 4;
    constexpr int64_t m = 32;
    constexpr int64_t k = 256;
    constexpr int64_t n = 128;
    // MX stores K/32 scales in pairs along the last axis.
    constexpr int64_t scalePair = 2;
    constexpr int64_t kPairs = k / (32 * scalePair);
    const ::TensorDesc out({batchSize, m, n}, ACL_FLOAT, ACL_FORMAT_ND);
    for (bool shareX1 : {false, true}) {
        SCOPED_TRACE(shareX1 ? "shared x1 and pertokenScale" : "shared x2 and scale");
        auto query = [shareX1, batchSize, &out](int64_t batch, int64_t scaleBatch, bool sharedScale,
                                                uint64_t& workspace) {
            const ::TensorDesc x1 = shareX1 ? ::TensorDesc({batch, m, k}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {0, k, 1},
                                                           0, {1, m, k}) :
                                              ::TensorDesc({batchSize, m, k}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
            const ::TensorDesc x2 = shareX1 ? ::TensorDesc({batchSize, k, n}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND) :
                                              ::TensorDesc({batch, k, n}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {0, n, 1},
                                                           0, {1, k, n});
            const ::TensorDesc pertokenScale = shareX1 && sharedScale ?
                                                   ::TensorDesc({scaleBatch, m, kPairs, scalePair}, ACL_FLOAT8_E8M0,
                                                                ACL_FORMAT_ND, {0, kPairs * scalePair, scalePair, 1}, 0,
                                                                {1, m, kPairs, scalePair}) :
                                                   ::TensorDesc(
                                                       {shareX1 ? scaleBatch : batchSize, m, kPairs, scalePair},
                                                       ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
            const ::TensorDesc scale = !shareX1 && sharedScale ?
                                           ::TensorDesc({scaleBatch, kPairs, n, scalePair}, ACL_FLOAT8_E8M0,
                                                        ACL_FORMAT_ND, {0, n * scalePair, scalePair, 1}, 0,
                                                        {1, kPairs, n, scalePair}) :
                                           ::TensorDesc({shareX1 ? batchSize : scaleBatch, kPairs, n, scalePair},
                                                        ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1, x2, scale, nullptr, pertokenScale, nullptr, false, false),
                                OUTPUT(out));
            const auto matrix = (shareX1 ? x1 : x2).ToAclType();
            const auto other = (shareX1 ? x2 : x1).ToAclType();
            const auto mxScale = (shareX1 ? pertokenScale : scale).ToAclType();
            Ops::NN::QuantMatmulBatchShapes shapes;
            const bool needsFold = Ops::NN::NeedCollapseQuantMatmulBroadcastBatch(
                matrix.get(), other.get(), mxScale.get(), out.ToAclType().get(), shapes);
            if (needsFold) {
                EXPECT_EQ(shapes.matrix.GetDim(0), 1);
                EXPECT_EQ(shapes.scale.GetDim(0), 1);
            }
            return std::make_pair(ut.TestGetWorkspaceSize(&workspace), needsFold);
        };
        uint64_t workspace = 0;
        uint64_t singleton = 0;
        ASSERT_THAT(query(batchSize, batchSize, true, workspace), testing::Pair(ACLNN_SUCCESS, true));
        ASSERT_THAT(query(1, 1, true, singleton), testing::Pair(ACLNN_SUCCESS, false));
        EXPECT_EQ(workspace, singleton);
        EXPECT_THAT(query(batchSize, batchSize, false, workspace), testing::Pair(ACLNN_SUCCESS, false));
        EXPECT_THAT(query(batchSize, 1, true, workspace), testing::Pair(ACLNN_ERR_PARAM_INVALID, false));
    }
}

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
