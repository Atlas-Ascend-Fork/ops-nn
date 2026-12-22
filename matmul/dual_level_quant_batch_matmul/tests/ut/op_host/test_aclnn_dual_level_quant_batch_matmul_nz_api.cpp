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
#include <gmock/gmock.h>
#include "gtest/gtest.h"
#include <thread>
#include <vector>
#include "../../../op_host/op_api/aclnn_dual_level_quant_matmul_nz.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

enum ContiguousType { CONTIGUOUS, TRANSPOSE_LAST_TWO_DIMS, NOT_CONTIGUOUS };

struct DualLevelQuantMatmulNzTestParam {
    string caseName;
    vector<int64_t> x1;
    vector<int64_t> x2;
    vector<int64_t> x1Level0Scale;
    vector<int64_t> x1Level1Scale;
    vector<int64_t> x2Level0Scale;
    vector<int64_t> x2Level1Scale;
    vector<int64_t> biasOptional;
    bool transposeX1;
    bool transposeX2;
    int64_t level0GroupSize;
    int64_t level1GroupSize;
    vector<int64_t> y;
    aclDataType x1Type;
    aclDataType x2Type;
    aclDataType x1Level0ScaleType;
    aclDataType x1Level1ScaleType;
    aclDataType x2Level0ScaleType;
    aclDataType x2Level1ScaleType;
    aclDataType biasOptionalType;
    aclDataType yType;
    aclFormat x1Format;
    aclFormat x2Format;
    aclFormat x1Level0ScaleFormat = ACL_FORMAT_ND;
    aclFormat x1Level1ScaleFormat = ACL_FORMAT_NCL;
    aclFormat x2Level0ScaleFormat = ACL_FORMAT_ND;
    aclFormat x2Level1ScaleFormat = ACL_FORMAT_NCL;
    aclFormat biasOptionalFormat = ACL_FORMAT_ND;
    aclFormat yFormat = ACL_FORMAT_ND;
    bool isBiasOptionalNotNull;
    aclnnStatus expectRet;
    ContiguousType ctgsX1 = CONTIGUOUS;
    ContiguousType ctgsX2 = CONTIGUOUS;
    ContiguousType ctgsX1Level0Scale = CONTIGUOUS;
    ContiguousType ctgsX1Level1Scale = CONTIGUOUS;
    ContiguousType ctgsX2Level0Scale = CONTIGUOUS;
    ContiguousType ctgsX2Level1Scale = CONTIGUOUS;
    ContiguousType ctgsBiasOptional = CONTIGUOUS;
    ContiguousType ctgsY = CONTIGUOUS;
};

class l2_dual_level_quant_batch_matmul_nz_test_dav3510
    : public testing::TestWithParam<DualLevelQuantMatmulNzTestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_dual_level_quant_batch_matmul_nz_test_dav3510 SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_dual_level_quant_batch_matmul_nz_test_dav3510 TearDown" << endl; }
};

static vector<int64_t> CreateFractalNZShape(const vector<int64_t>& viewShape, const aclDataType& dtype)
{
    if (viewShape.size() < 2) { // 维度小于2维无法转Nz
        throw invalid_argument("size of viewShape must >= 2 when create fractalNz shape, actual is " +
                               viewShape.size());
    }
    // 对于非int8/int4/int32的dtype，仍按int8的block大小构造Nz存储shape，仅用于测试非法dtype场景

    // nd转Nz时会把viewShape最后2维拆成4维
    vector<int64_t> storageShape(viewShape.size() + 2, 0);
    // nd转Nz时除了viewShape最后2维，其余维度保持不变
    copy(viewShape.begin(), viewShape.end() - 2, storageShape.begin());
    // nd: (b1, b2, x, y)
    // Nz: (b1, b2, ceil(y / 32), ceil(x / 16), 16, 32) int8
    int64_t x = viewShape[viewShape.size() - 2];
    int64_t y = viewShape[viewShape.size() - 1];
    storageShape[storageShape.size() - 4] = ceil(static_cast<double>(y) / 32); // 倒数第4维度，16为新的倒数第1维大小
    storageShape[storageShape.size() - 3] = ceil(static_cast<double>(x) / 16); // 倒数第3维度，16为新的倒数第2维大小
    storageShape[storageShape.size() - 2] = 16;                                // 倒数第2维度，固定为16
    storageShape[storageShape.size() - 1] = 32;                                // 倒数第1维度，需要32B对齐
    return storageShape;
}

static vector<int64_t> CreateContiguousStride(const vector<int64_t>& viewShape)
{
    vector<int64_t> strides(viewShape.size(), 1);
    if (strides.size() < 2) { // 把每个维度累乘起来，小于2维时无变化
        return strides;
    }
    // 从倒数第2维开始更新每个维度实际在存储上的偏移，倒数第1维偏移为1不用算
    for (int64_t i = viewShape.size() - 2; i >= 0; i--) {
        strides[i] = viewShape[i] * strides[i + 1];
    }
    return strides;
}

static aclTensor* CreateAclTensor(const vector<int64_t>& viewShape, const aclDataType& dtype, const aclFormat& format,
                                  const vector<int64_t>& stride, int64_t offset, const vector<int64_t>& originalShape)
{
    vector<int64_t> storageShape;
    if (format == ACL_FORMAT_FRACTAL_NZ) {
        storageShape = CreateFractalNZShape(viewShape, dtype);
    } else {
        storageShape = originalShape;
    }

    auto tensor = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stride.data(), offset, format,
                                  storageShape.data(), storageShape.size(), nullptr);
    if (originalShape.size() == 3) { // 创建3维的tensor
        tensor->SetOriginalShape(op::Shape{originalShape[0], originalShape[1], originalShape[2]});
    } else if (originalShape.size() == 2) { // 创建2维的tensor
        tensor->SetOriginalShape(op::Shape{originalShape[0], originalShape[1]});
    } else if (originalShape.size() == 1) { // 创建1维的tensor
        tensor->SetOriginalShape(op::Shape{originalShape[0]});
    } else {
        throw invalid_argument("only supports originalShape.size() in (1,2,3), actual is " + originalShape.size());
    }
    return tensor;
}

static aclTensor* CreateTensorDesc(const vector<int64_t>& viewShape, const aclDataType& dtype, const aclFormat& format,
                                   const ContiguousType& ctgsType)
{
    vector<int64_t> strides;
    vector<int64_t> originalShape;
    int sum = 0;
    switch (ctgsType) {
        case CONTIGUOUS:
            return CreateAclTensor(viewShape, dtype, format, strides, 0, viewShape);
            break;
        case TRANSPOSE_LAST_TWO_DIMS:
            if (viewShape.size() < 2) { // 最后2维已交换的数据的viewShape的维度尺寸不应小于2
                throw invalid_argument(
                    "size of viewShape must >= 2 when ContiguousType is TRANSPOSE_LAST_TWO_DIMS, actual is " +
                    viewShape.size());
            }
            // viewShape     (y, x)
            // stride        (1, y)
            // storage_shape (x, y)
            strides = CreateContiguousStride(viewShape);
            // 交换步长数组的最后2维
            swap(strides[viewShape.size() - 1], strides[viewShape.size() - 2]);
            originalShape = viewShape;
            // 交换形状的最后2维
            swap(originalShape[viewShape.size() - 1], originalShape[viewShape.size() - 2]);
            return CreateAclTensor(viewShape, dtype, format, strides, 0, originalShape);
            break;
        case NOT_CONTIGUOUS:
            sum = std::accumulate(viewShape.begin(), viewShape.end(), 0);
            if (sum <= 1) {
                throw invalid_argument("sum of viewShape must > 1 when ContiguousType is NOT_CONTIGUOUS, actual is " +
                                       viewShape.size());
            }
            if (format == ACL_FORMAT_FRACTAL_NZ) {
                throw invalid_argument("not supported format is FRACTAL_NZ with NOT_CONTIGUOUS");
            }
            strides = CreateContiguousStride(viewShape);
            strides.back() = 2; // 2是为了验证步长数组最后1维不为1的非连续用例
            originalShape = viewShape;
            originalShape.back() *= 2; // 因为步长数组最后1维为2，所以实际在内存上的形状最后1维扩大到2倍
            // viewShape     (x, y)
            // stride        (y, 2)
            // storage_shape (x, 2*y)
            return CreateAclTensor(viewShape, dtype, format, strides, 0, originalShape);
            break;
        default:
            throw invalid_argument("not supported ContiguousType " + static_cast<int>(ctgsType));
            break;
    }
}

static void TestOneParamCase(const DualLevelQuantMatmulNzTestParam& param, NpuArch arch = Ops::Base::DAV_3510)
{
    std::cout << "run case start: " << param.caseName << std::endl;
    // 引用op_api_ut_common中的符号，确保libop_api_ut_common.so被链接，从而提供LegacyCommonMgr桩
    (void)GetOpUtSrcPath();
    op::NpuArchManager archManager(arch);
    aclTensor* x1 = CreateTensorDesc(param.x1, param.x1Type, param.x1Format, param.ctgsX1);
    aclTensor* x2 = CreateTensorDesc(param.x2, param.x2Type, param.x2Format, param.ctgsX2);
    aclTensor* x1Level0Scale = CreateTensorDesc(param.x1Level0Scale, param.x1Level0ScaleType, param.x1Level0ScaleFormat,
                                                param.ctgsX1Level0Scale);
    aclTensor* x1Level1Scale = CreateTensorDesc(param.x1Level1Scale, param.x1Level1ScaleType, param.x1Level1ScaleFormat,
                                                param.ctgsX1Level1Scale);
    aclTensor* x2Level0Scale = CreateTensorDesc(param.x2Level0Scale, param.x2Level0ScaleType, param.x2Level0ScaleFormat,
                                                param.ctgsX2Level0Scale);
    aclTensor* x2Level1Scale = CreateTensorDesc(param.x2Level1Scale, param.x2Level1ScaleType, param.x2Level1ScaleFormat,
                                                param.ctgsX2Level1Scale);
    aclTensor* biasOptional = nullptr;
    if (param.isBiasOptionalNotNull) {
        biasOptional = CreateTensorDesc(param.biasOptional, param.biasOptionalType, param.biasOptionalFormat,
                                        param.ctgsBiasOptional);
    }
    aclTensor* y = CreateTensorDesc(param.y, param.yType, param.yFormat, param.ctgsY);

    uint64_t workspaceSize = 0U;
    aclOpExecutor* exe = nullptr;
    aclnnStatus aclRet = aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize(
        x1, x2, x1Level0Scale, x2Level0Scale, x1Level1Scale, x2Level1Scale, biasOptional, param.transposeX1,
        param.transposeX2, param.level0GroupSize, param.level1GroupSize, y, &workspaceSize, &exe);
    EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "run case end:" << param.caseName << std::endl;
    if (param.expectRet == ACLNN_SUCCESS) {
        EXPECT_NE(exe, nullptr);
    }
    delete exe;
    for (auto* tensor : {x1, x2, x1Level0Scale, x2Level0Scale, x1Level1Scale, x2Level1Scale, biasOptional, y}) {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
    }
}

TEST_P(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_generalTest)
{
    DualLevelQuantMatmulNzTestParam param = GetParam();
    TestOneParamCase(param);
}

static DualLevelQuantMatmulNzTestParam MakeBaseParam(const string& caseName, aclnnStatus expectRet = ACLNN_SUCCESS)
{
    DualLevelQuantMatmulNzTestParam p;
    p.caseName = caseName;
    p.x1 = {1, 7168};
    p.x2 = {1536, 3584};
    p.x1Level0Scale = {1, 14};
    p.x1Level1Scale = {1, 112, 2};
    p.x2Level0Scale = {14, 1536};
    p.x2Level1Scale = {1536, 112, 2};
    p.biasOptional = {1536};
    p.transposeX1 = false;
    p.transposeX2 = true;
    p.level0GroupSize = 512;
    p.level1GroupSize = 32;
    p.y = {1, 1536};
    p.x1Type = ACL_FLOAT4_E2M1;
    p.x2Type = ACL_INT8;
    p.x1Level0ScaleType = ACL_FLOAT;
    p.x1Level1ScaleType = ACL_FLOAT8_E8M0;
    p.x2Level0ScaleType = ACL_FLOAT;
    p.x2Level1ScaleType = ACL_FLOAT8_E8M0;
    p.biasOptionalType = ACL_FLOAT;
    p.yType = ACL_FLOAT16;
    p.x1Format = ACL_FORMAT_ND;
    p.x2Format = ACL_FORMAT_FRACTAL_NZ;
    p.isBiasOptionalNotNull = true;
    p.expectRet = expectRet;
    return p;
}

namespace {
TEST(DualLevelArchTest, RejectsUnsupported960PR)
{
    auto param = MakeBaseParam("unsupported_960pr", ACLNN_ERR_RUNTIME_ERROR);
    TestOneParamCase(param, Ops::Base::DAV_9202);
}

class DualLevelScaleTest : public testing::TestWithParam<NpuArch> {};

TEST_P(DualLevelScaleTest, AcceptsIndependentLevel1Layouts)
{
    for (bool x1Nd : {true, false}) {
        SCOPED_TRACE(x1Nd);
        auto param = MakeBaseParam("mixed_level1_layout");
        param.x1Level1ScaleFormat = x1Nd ? ACL_FORMAT_ND : ACL_FORMAT_NCL;
        param.x2Level1ScaleFormat = x1Nd ? ACL_FORMAT_NCL : ACL_FORMAT_ND;
        param.yType = ACL_BF16;
        param.isBiasOptionalNotNull = false;
        TestOneParamCase(param, GetParam());
    }
}

TEST_P(DualLevelScaleTest, RejectsNonContiguousWeightScales)
{
    auto param = MakeBaseParam("strided_weight_scale", ACLNN_ERR_PARAM_INVALID);
    param.ctgsX2Level0Scale = NOT_CONTIGUOUS;
    TestOneParamCase(param, GetParam());
    param.ctgsX2Level0Scale = CONTIGUOUS;
    param.ctgsX2Level1Scale = NOT_CONTIGUOUS;
    TestOneParamCase(param, GetParam());
}

TEST_P(DualLevelScaleTest, RejectsWrongLevel0Rank)
{
    auto param = MakeBaseParam("invalid_level0_rank", ACLNN_ERR_PARAM_INVALID);
    param.x2Level0Scale = {14 * 1536};
    TestOneParamCase(param, GetParam());
    param.x2Level0Scale = {1, 14, 1536};
    TestOneParamCase(param, GetParam());
}

TEST_P(DualLevelScaleTest, RejectsFlattenedLevel1Pairs)
{
    auto param = MakeBaseParam("flattened_level1_pairs", ACLNN_ERR_PARAM_INVALID);
    param.x2Level1ScaleFormat = ACL_FORMAT_ND;
    param.x2Level1Scale = {1536, 224};
    TestOneParamCase(param, GetParam());
}

TEST_P(DualLevelScaleTest, PackedKMustMatchAfterUnpacking)
{
    auto param = MakeBaseParam("one_level0_group");
    param.x1 = {16, 512};
    param.x2 = {1536, 256};
    param.x1Level0Scale = {16, 1};
    param.x2Level0Scale = {1, 1536};
    param.x1Level1Scale = {16, 8, 2};
    param.x2Level1Scale = {1536, 8, 2};
    param.y = {16, 1536};
    TestOneParamCase(param, GetParam());

    param.x2.back() -= 1;
    param.expectRet = ACLNN_ERR_PARAM_INVALID;
    TestOneParamCase(param, GetParam());
}

INSTANTIATE_TEST_SUITE_P(Ascend950, DualLevelScaleTest, testing::Values(Ops::Base::DAV_3510));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, DualLevelScaleTest, testing::Values(Ops::Base::DAV_9201));
} // namespace

static vector<DualLevelQuantMatmulNzTestParam> MakeCasesParams()
{
    vector<DualLevelQuantMatmulNzTestParam> cases;

    cases.push_back(MakeBaseParam("Dav3510_case_dual_a4w4_weight_nz"));

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_dtype", ACLNN_ERR_PARAM_INVALID);
        p.x1Type = ACL_FLOAT16;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_y_dtype", ACLNN_ERR_PARAM_INVALID);
        p.yType = ACL_FLOAT;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_nd_format", ACLNN_ERR_PARAM_INVALID);
        p.x2Format = ACL_FORMAT_ND;
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_dtype", ACLNN_ERR_PARAM_INVALID);
        p.x2Type = ACL_FLOAT16;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l0_scale_dtype", ACLNN_ERR_PARAM_INVALID);
        p.x1Level0ScaleType = ACL_FLOAT16;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l1_scale_dtype", ACLNN_ERR_PARAM_INVALID);
        p.x1Level1ScaleType = ACL_FLOAT;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_l0_scale_dtype", ACLNN_ERR_PARAM_INVALID);
        p.x2Level0ScaleType = ACL_FLOAT16;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_l1_scale_dtype", ACLNN_ERR_PARAM_INVALID);
        p.x2Level1ScaleType = ACL_FLOAT;
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_format", ACLNN_ERR_PARAM_INVALID);
        p.x1Format = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l0_scale_format", ACLNN_ERR_PARAM_INVALID);
        p.x1Level0ScaleFormat = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l1_scale_format", ACLNN_ERR_PARAM_INVALID);
        p.x1Level1ScaleFormat = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_l0_scale_format", ACLNN_ERR_PARAM_INVALID);
        p.x2Level0ScaleFormat = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_l1_scale_format", ACLNN_ERR_PARAM_INVALID);
        p.x2Level1ScaleFormat = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_bias_format", ACLNN_ERR_PARAM_INVALID);
        p.biasOptionalFormat = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_1d", ACLNN_ERR_PARAM_INVALID);
        p.x1 = {7168};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_3d", ACLNN_ERR_PARAM_INVALID);
        p.x2 = {1, 1536, 3584};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_y_1d", ACLNN_ERR_PARAM_INVALID);
        p.y = {1536};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_bias_3d", ACLNN_ERR_PARAM_INVALID);
        p.biasOptional = {1, 1, 1536};
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_k_odd", ACLNN_ERR_PARAM_INVALID);
        p.x1 = {1, 7169};
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_not_contiguous", ACLNN_ERR_PARAM_INVALID);
        p.ctgsX1 = NOT_CONTIGUOUS;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_y_not_contiguous", ACLNN_ERR_PARAM_INVALID);
        p.ctgsY = NOT_CONTIGUOUS;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l0_scale_not_contiguous", ACLNN_ERR_PARAM_INVALID);
        p.ctgsX1Level0Scale = NOT_CONTIGUOUS;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l1_scale_not_contiguous", ACLNN_ERR_PARAM_INVALID);
        p.ctgsX1Level1Scale = NOT_CONTIGUOUS;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_bias_not_contiguous", ACLNN_ERR_PARAM_INVALID);
        p.ctgsBiasOptional = NOT_CONTIGUOUS;
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_k_mismatch", ACLNN_ERR_PARAM_INVALID);
        p.x2 = {1536, 1792};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_m_lt_1", ACLNN_ERR_PARAM_INVALID);
        p.x1 = {0, 7168};
        p.y = {0, 1536};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_y_m_mismatch", ACLNN_ERR_PARAM_INVALID);
        p.y = {2, 1536};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_y_n_mismatch", ACLNN_ERR_PARAM_INVALID);
        p.y = {1, 1000};
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_bias_2d", ACLNN_ERR_PARAM_INVALID);
        p.biasOptional = {1, 1536};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_bias_shape_mismatch", ACLNN_ERR_PARAM_INVALID);
        p.biasOptional = {1000};
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_transpose_x1", ACLNN_ERR_PARAM_INVALID);
        p.transposeX1 = true;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_transpose_x2", ACLNN_ERR_PARAM_INVALID);
        p.transposeX2 = false;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_level0_group_size", ACLNN_ERR_PARAM_INVALID);
        p.level0GroupSize = 256;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_level1_group_size", ACLNN_ERR_PARAM_INVALID);
        p.level1GroupSize = 16;
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_invalid_y_format", ACLNN_ERR_PARAM_INVALID);
        p.yFormat = ACL_FORMAT_NCHW;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_bias_dtype", ACLNN_ERR_PARAM_INVALID);
        p.biasOptionalType = ACL_FLOAT16;
        cases.push_back(p);
    }
    {
        // x2为NZ_C0_2格式时可通过入口IsNzFormat检查，但CheckTensorX2仅支持FORMAT_FRACTAL_NZ，应返回参数错误
        auto p = MakeBaseParam("Dav3510_case_invalid_x2_nz_c0_2_format", ACLNN_ERR_PARAM_INVALID);
        p.x2Format = ACL_FORMAT_FRACTAL_NZ_C0_2;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_k_lt_1", ACLNN_ERR_PARAM_INVALID);
        p.x1 = {1, 0};
        p.x2 = {1536, 0};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_n_lt_1", ACLNN_ERR_PARAM_INVALID);
        p.x2 = {0, 3584};
        p.y = {1, 0};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l0_scale_3d", ACLNN_ERR_PARAM_INVALID);
        p.x1Level0Scale = {1, 14, 1};
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_invalid_x1_l1_scale_2d", ACLNN_ERR_PARAM_INVALID);
        p.x1Level1Scale = {1, 112};
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_success_no_bias");
        p.isBiasOptionalNotNull = false;
        cases.push_back(p);
    }

    {
        auto p = MakeBaseParam("Dav3510_case_success_y_bf16");
        p.yType = ACL_BF16;
        cases.push_back(p);
    }
    {
        auto p = MakeBaseParam("Dav3510_case_success_l1_scale_nd_format");
        p.x1Level1ScaleFormat = ACL_FORMAT_ND;
        p.x2Level1ScaleFormat = ACL_FORMAT_ND;
        cases.push_back(p);
    }

    return cases;
}

static vector<DualLevelQuantMatmulNzTestParam> casesParamsDav3510Vec = MakeCasesParams();

INSTANTIATE_TEST_SUITE_P(Dav3510_DualLevelQuantMatmulNz, l2_dual_level_quant_batch_matmul_nz_test_dav3510,
                         testing::ValuesIn(casesParamsDav3510Vec));

static void ThreadFunc(const DualLevelQuantMatmulNzTestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const DualLevelQuantMatmulNzTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_multi_thread)
{
    // 用3个线程测试
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TestMultiThread(casesParamsDav3510Vec.data(), casesParamsDav3510Vec.size(), 3);
}

TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_unsupported_soc)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto param = MakeBaseParam("Dav3510_case_unsupported_soc");

    aclTensor* x1 = CreateTensorDesc(param.x1, param.x1Type, param.x1Format, param.ctgsX1);
    aclTensor* x2 = CreateTensorDesc(param.x2, param.x2Type, param.x2Format, param.ctgsX2);
    aclTensor* x1Level0Scale = CreateTensorDesc(param.x1Level0Scale, param.x1Level0ScaleType, param.x1Level0ScaleFormat,
                                                param.ctgsX1Level0Scale);
    aclTensor* x1Level1Scale = CreateTensorDesc(param.x1Level1Scale, param.x1Level1ScaleType, param.x1Level1ScaleFormat,
                                                param.ctgsX1Level1Scale);
    aclTensor* x2Level0Scale = CreateTensorDesc(param.x2Level0Scale, param.x2Level0ScaleType, param.x2Level0ScaleFormat,
                                                param.ctgsX2Level0Scale);
    aclTensor* x2Level1Scale = CreateTensorDesc(param.x2Level1Scale, param.x2Level1ScaleType, param.x2Level1ScaleFormat,
                                                param.ctgsX2Level1Scale);
    aclTensor* biasOptional = CreateTensorDesc(param.biasOptional, param.biasOptionalType, param.biasOptionalFormat,
                                               param.ctgsBiasOptional);
    aclTensor* y = CreateTensorDesc(param.y, param.yType, param.yFormat, param.ctgsY);

    uint64_t workspaceSize = 0U;
    aclOpExecutor* exe = nullptr;
    aclnnStatus aclRet = aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize(
        x1, x2, x1Level0Scale, x2Level0Scale, x1Level1Scale, x2Level1Scale, biasOptional, param.transposeX1,
        param.transposeX2, param.level0GroupSize, param.level1GroupSize, y, &workspaceSize, &exe);
    EXPECT_EQ(aclRet, ACLNN_ERR_RUNTIME_ERROR);
}

TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_nullptr_check)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    uint64_t workspaceSize = 0U;
    aclOpExecutor* exe = nullptr;
    aclnnStatus aclRet = aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                           nullptr, nullptr, false, true, 512, 32,
                                                                           nullptr, &workspaceSize, &exe);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 逐个将必选输入置空，覆盖CheckNotNull中每个Tensor的空指针校验分支
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_nullptr_each_input)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto param = MakeBaseParam("Dav3510_case_nullptr_each_input");
    // 必选Tensor在接口入参中的顺序: x1, x2, x1Level0Scale, x2Level0Scale, x1Level1Scale, x2Level1Scale, y
    constexpr size_t mandatoryTensorNum = 7;
    for (size_t nullIdx = 0; nullIdx < mandatoryTensorNum; nullIdx++) {
        aclTensor* tensors[mandatoryTensorNum] = {
            CreateTensorDesc(param.x1, param.x1Type, param.x1Format, param.ctgsX1),
            CreateTensorDesc(param.x2, param.x2Type, param.x2Format, param.ctgsX2),
            CreateTensorDesc(param.x1Level0Scale, param.x1Level0ScaleType, param.x1Level0ScaleFormat,
                             param.ctgsX1Level0Scale),
            CreateTensorDesc(param.x2Level0Scale, param.x2Level0ScaleType, param.x2Level0ScaleFormat,
                             param.ctgsX2Level0Scale),
            CreateTensorDesc(param.x1Level1Scale, param.x1Level1ScaleType, param.x1Level1ScaleFormat,
                             param.ctgsX1Level1Scale),
            CreateTensorDesc(param.x2Level1Scale, param.x2Level1ScaleType, param.x2Level1ScaleFormat,
                             param.ctgsX2Level1Scale),
            CreateTensorDesc(param.y, param.yType, param.yFormat, param.ctgsY),
        };
        aclTensor* biasOptional = CreateTensorDesc(param.biasOptional, param.biasOptionalType, param.biasOptionalFormat,
                                                   param.ctgsBiasOptional);
        tensors[nullIdx] = nullptr;

        uint64_t workspaceSize = 0U;
        aclOpExecutor* exe = nullptr;
        aclnnStatus aclRet = aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize(
            tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], biasOptional, param.transposeX1,
            param.transposeX2, param.level0GroupSize, param.level1GroupSize, tensors[6], &workspaceSize, &exe);
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR) << "nullIdx = " << nullIdx;
    }
}

// DAV_9201架构下全流程执行成功，覆盖CheckSocValid中DAV_9201分支
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav9201_general_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    auto param = MakeBaseParam("Dav9201_case_dual_a4w4_weight_nz");
    aclTensor* x1 = CreateTensorDesc(param.x1, param.x1Type, param.x1Format, param.ctgsX1);
    aclTensor* x2 = CreateTensorDesc(param.x2, param.x2Type, param.x2Format, param.ctgsX2);
    aclTensor* x1Level0Scale = CreateTensorDesc(param.x1Level0Scale, param.x1Level0ScaleType, param.x1Level0ScaleFormat,
                                                param.ctgsX1Level0Scale);
    aclTensor* x1Level1Scale = CreateTensorDesc(param.x1Level1Scale, param.x1Level1ScaleType, param.x1Level1ScaleFormat,
                                                param.ctgsX1Level1Scale);
    aclTensor* x2Level0Scale = CreateTensorDesc(param.x2Level0Scale, param.x2Level0ScaleType, param.x2Level0ScaleFormat,
                                                param.ctgsX2Level0Scale);
    aclTensor* x2Level1Scale = CreateTensorDesc(param.x2Level1Scale, param.x2Level1ScaleType, param.x2Level1ScaleFormat,
                                                param.ctgsX2Level1Scale);
    aclTensor* biasOptional = CreateTensorDesc(param.biasOptional, param.biasOptionalType, param.biasOptionalFormat,
                                               param.ctgsBiasOptional);
    aclTensor* y = CreateTensorDesc(param.y, param.yType, param.yFormat, param.ctgsY);

    uint64_t workspaceSize = 0U;
    aclOpExecutor* exe = nullptr;
    aclnnStatus aclRet = aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize(
        x1, x2, x1Level0Scale, x2Level0Scale, x1Level1Scale, x2Level1Scale, biasOptional, param.transposeX1,
        param.transposeX2, param.level0GroupSize, param.level1GroupSize, y, &workspaceSize, &exe);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_NE(exe, nullptr);
}

TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_phase2_run)
{
    aclnnStatus aclRet = aclnnDualLevelQuantMatmulWeightNz(nullptr, 0, nullptr, nullptr);
    EXPECT_NE(aclRet, ACLNN_SUCCESS);
}

// ==================== 直调白盒用例 ====================
// 沿用本仓先例 matmul/batch_mat_mul_v3/tests/ut/op_host/test_aclnn_batch_matmul.cpp 的直调手法：
// 直接 #include 被测源文件，对其内部静态函数做白盒单测。下列分支在公共API入口下不可达：
//   - CheckTensorX2Ref 失败分支：InputTensorProcess 必先将 x2Ref 的 dtype 改写为 FLOAT4_E2M1；
//   - SetNZC0FormatToNZFormat 的 NZ_C0_2 转换分支：CheckTensorX2 仅放行 FORMAT_FRACTAL_NZ；
//   - ModifyTensorDtype 的 tensorMod 为空分支：唯一调用点恒传非空 tensor。
// 隔离手段（宏作用域仅覆盖下列被 include 的源文件副本，include 结束后立即 #undef，先例同
// rtGetSocSpec 改名手法）：
//   - 重命名接口符号：避免本用例目标内编译出的接口定义抢占 libophost_nn_opapi.so 的同源
//     定义，保证既有用例仍执行so内的正式实现；
//   - 重命名 l0op/SwapLastTwoDimValue 依赖到本地桩符号：l0op 实现在
//     libopapi_math_stub.so（不在可执行文件链接行），SwapLastTwoDimValue 在 so 内为隐藏符号，
//     直连副本引用它们均无法解析，改由下方本地桩满足链接（桩不被用例执行）。
//   - OP_LOG_LIBOPAPI_ONLY 与 ophost_nn_opapi_obj 编译参数（func.cmake）保持一致，防止
//     opbase 的 op_common/log/log.h 以 GetOpInfo 版 OP_LOGE 覆盖 CANN opdev/op_log.h 的
//     errno 版定义，导致 aclnn_kernels/op_error_check.h 中 OP_LOGE(int) 编译失败。
#define OP_LOG_LIBOPAPI_ONLY
#define aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize DlqbmUtHiddenGetWorkspaceSize
#define aclnnDualLevelQuantMatmulWeightNz DlqbmUtHiddenRun
#define l0op dlqbm_ut_l0op
#define SwapLastTwoDimValue DlqbmUtSwapLastTwoDimValue
#include "../../../op_host/op_api/aclnn_dual_level_quant_matmul.cpp"
#undef SwapLastTwoDimValue
#undef l0op
#undef aclnnDualLevelQuantMatmulWeightNz
#undef aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize
#undef OP_LOG_LIBOPAPI_ONLY

// 链接期弱桩：被测源文件副本的日志宏（OP_LOGE_LIBOPAPI_REPORT）直接引用 CheckLogLevel/
// DlogRecord（强符号位于 libunified_dlog.so，不在 UT 可执行文件链接行上）。弱定义仅满足静态
// 链接；运行时 libunified_dlog.so 的强符号按 ELF 规则抢占弱定义，实际日志行为不受影响。
extern "C" __attribute__((weak)) int32_t CheckLogLevel(int32_t moduleId, int32_t logLevel)
{
    (void)moduleId;
    (void)logLevel;
    return 0;
}

extern "C" __attribute__((weak)) void DlogRecord(int32_t moduleId, int32_t level, const char* fmt, ...)
{
    (void)moduleId;
    (void)level;
    (void)fmt;
}

// 本地链接桩：满足被 include 副本（重命名后的死代码）对 l0op/SwapLastTwoDimValue 的符号
// 引用，签名与重命名后头文件中的声明一致；不被任何用例执行。
namespace dlqbm_ut_l0op {
const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor* executor)
{
    (void)executor;
    return x;
}

const aclTensor* ViewCopy(const aclTensor* x, const aclTensor* y, aclOpExecutor* executor)
{
    (void)executor;
    return y;
}

const aclTensor* DualLevelQuantBatchMatmul(const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Level0Scale,
                                           const aclTensor* x2Level0Scale, const aclTensor* x1Level1Scale,
                                           const aclTensor* x2Level1Scale, const aclTensor* optionalBias, int64_t dtype,
                                           bool transposeX1, bool transposeX2, int64_t level0GroupSize,
                                           int64_t level1GroupSize, aclOpExecutor* executor)
{
    (void)x2;
    (void)x1Level0Scale;
    (void)x2Level0Scale;
    (void)x1Level1Scale;
    (void)x2Level1Scale;
    (void)optionalBias;
    (void)dtype;
    (void)transposeX1;
    (void)transposeX2;
    (void)level0GroupSize;
    (void)level1GroupSize;
    // 返回非空tensor，使重命名副本的接口成功路径（ViewCopy/workspaceSize/ReleaseTo）可被执行
    (void)x1;
    return executor->AllocTensor(op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, op::Format::FORMAT_ND);
}
} // namespace dlqbm_ut_l0op

namespace Ops {
namespace NN {
// 与 matmul_util.h 中 SwapLastTwoDimValue 语义一致的本地实现（死代码，仅满足链接）
op::Shape DlqbmUtSwapLastTwoDimValue(const op::Shape tensorShape, int64_t last, int64_t secondLast)
{
    op::Shape shape = tensorShape;
    int64_t dimNum = static_cast<int64_t>(shape.GetDimNum());
    std::swap(shape[dimNum - last], shape[dimNum - secondLast]);
    return shape;
}
} // namespace NN
} // namespace Ops

// 直调 CheckTensorX2Ref：覆盖 dtype 校验失败分支（PR 变更行 return ACLNN_ERR_PARAM_INVALID）
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_x2ref_dtype_check_direct)
{
    // dtype 不在 {FLOAT4_E2M1} 支持列表内，走校验失败分支
    aclTensor* x2RefInvalid = CreateTensorDesc({1536, 3584}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, CONTIGUOUS);
    EXPECT_EQ(CheckTensorX2Ref(x2RefInvalid), ACLNN_ERR_PARAM_INVALID);

    // dtype 为转换后的 FLOAT4_E2M1，校验通过
    aclTensor* x2RefValid = CreateTensorDesc({1536, 3584}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, CONTIGUOUS);
    EXPECT_EQ(CheckTensorX2Ref(x2RefValid), ACLNN_SUCCESS);
}

// 调用方 CHECK_RET 传播：x2Ref 非法 dtype 时，包含该校验的调用方应返回 161002，而不是按成功放行
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_x2ref_invalid_dtype_caller_ret)
{
    auto param = MakeBaseParam("Dav3510_case_x2ref_invalid_dtype_caller");
    aclTensor* x1 = CreateTensorDesc(param.x1, param.x1Type, param.x1Format, param.ctgsX1);
    aclTensor* y = CreateTensorDesc(param.y, param.yType, param.yFormat, param.ctgsY);
    // dtype 不在 {FLOAT4_E2M1} 支持列表内，调用方 CHECK_RET 应透传 ACLNN_ERR_PARAM_INVALID（161002）
    aclTensor* x2RefInvalid = CreateTensorDesc({1536, 7168}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, CONTIGUOUS);
    EXPECT_EQ(CheckX2RefAndOutputShape(x1, x2RefInvalid, nullptr, y), static_cast<aclnnStatus>(161002));

    // dtype 为转换后的 FLOAT4_E2M1，调用方放行
    aclTensor* x2RefValid = CreateTensorDesc({1536, 7168}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, CONTIGUOUS);
    EXPECT_EQ(CheckX2RefAndOutputShape(x1, x2RefValid, nullptr, y), ACLNN_SUCCESS);
}

// 直调 SetNZC0FormatToNZFormat：覆盖 NZ_C0_2 转 FRACTAL_NZ 的格式转换分支
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_nz_c02_to_nz_convert_direct)
{
    // NZ_C0_2 输入：view/original 格式置为 ND，storage 格式转为 FRACTAL_NZ
    aclTensor* c02Input = CreateTensorDesc({1536, 3584}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ_C0_2, CONTIGUOUS);
    EXPECT_EQ(SetNZC0FormatToNZFormat(c02Input), ACLNN_SUCCESS);
    EXPECT_EQ(c02Input->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_EQ(c02Input->GetViewFormat(), op::Format::FORMAT_ND);
    EXPECT_EQ(c02Input->GetOriginalFormat(), op::Format::FORMAT_ND);

    // 非 NZ_C0_2 输入：格式保持不变
    aclTensor* nzInput = CreateTensorDesc({1536, 3584}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, CONTIGUOUS);
    EXPECT_EQ(SetNZC0FormatToNZFormat(nzInput), ACLNN_SUCCESS);
    EXPECT_EQ(nzInput->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_EQ(nzInput->GetViewFormat(), op::Format::FORMAT_FRACTAL_NZ);
}

// 直调 ModifyTensorDtype：覆盖 tensorMod 为空时经 CreateView 创建视图的分支
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_modify_tensor_dtype_direct)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    const aclTensor* x2 = CreateTensorDesc({1536, 3584}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, CONTIGUOUS);
    const aclTensor* x2Ref = x2;
    EXPECT_EQ(ModifyTensorDtype(x2Ref, nullptr, DataType::DT_FLOAT4_E2M1, uniqueExecutor.get()), ACLNN_SUCCESS);
    EXPECT_NE(x2Ref, x2);
    EXPECT_EQ(x2Ref->GetDataType(), DataType::DT_FLOAT4_E2M1);
}

// 驱动重命名后的接口副本（DlqbmUtHidden*）走通完整成功路径：校验/预处理/EnableContiguous/
// 落workspace各环节均在副本内执行，覆盖副本内仅被公共入口可达的语句；公共入口的真实行为
// 仍由上方调用 so 内正式实现的用例承接
TEST_F(l2_dual_level_quant_batch_matmul_nz_test_dav3510, dav3510_hidden_copy_full_flow_direct)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto param = MakeBaseParam("Dav3510_case_hidden_copy_full_flow");
    aclTensor* x1 = CreateTensorDesc(param.x1, param.x1Type, param.x1Format, param.ctgsX1);
    aclTensor* x2 = CreateTensorDesc(param.x2, param.x2Type, param.x2Format, param.ctgsX2);
    aclTensor* x1Level0Scale = CreateTensorDesc(param.x1Level0Scale, param.x1Level0ScaleType, param.x1Level0ScaleFormat,
                                                param.ctgsX1Level0Scale);
    aclTensor* x1Level1Scale = CreateTensorDesc(param.x1Level1Scale, param.x1Level1ScaleType, param.x1Level1ScaleFormat,
                                                param.ctgsX1Level1Scale);
    aclTensor* x2Level0Scale = CreateTensorDesc(param.x2Level0Scale, param.x2Level0ScaleType, param.x2Level0ScaleFormat,
                                                param.ctgsX2Level0Scale);
    aclTensor* x2Level1Scale = CreateTensorDesc(param.x2Level1Scale, param.x2Level1ScaleType, param.x2Level1ScaleFormat,
                                                param.ctgsX2Level1Scale);
    aclTensor* biasOptional = CreateTensorDesc(param.biasOptional, param.biasOptionalType, param.biasOptionalFormat,
                                               param.ctgsBiasOptional);
    aclTensor* y = CreateTensorDesc(param.y, param.yType, param.yFormat, param.ctgsY);

    uint64_t workspaceSize = 0U;
    aclOpExecutor* exe = nullptr;
    aclnnStatus aclRet = DlqbmUtHiddenGetWorkspaceSize(
        x1, x2, x1Level0Scale, x2Level0Scale, x1Level1Scale, x2Level1Scale, biasOptional, param.transposeX1,
        param.transposeX2, param.level0GroupSize, param.level1GroupSize, y, &workspaceSize, &exe);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_NE(exe, nullptr);

    // 与 dav3510_phase2_run 同法驱动副本的二段接口（空executor安全返回错误）
    aclnnStatus runRet = DlqbmUtHiddenRun(nullptr, 0, nullptr, nullptr);
    EXPECT_NE(runRet, ACLNN_SUCCESS);
}
