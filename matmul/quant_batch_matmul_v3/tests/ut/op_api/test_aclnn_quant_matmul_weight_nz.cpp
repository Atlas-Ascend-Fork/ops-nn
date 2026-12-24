/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <float.h>
#include <thread>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include <fstream>
#include <memory>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_quant_matmul_weight_nz.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"
#include "op_common/op_host/util/op_const_def.h"
using namespace ut_str;

using namespace std;
using namespace op;

struct QuantBatchMatmulWeightNzParam {
    string caseName;
    string arch;

    vector<int64_t> x1Shape;
    aclDataType x1Type;
    aclFormat x1Format;
    vector<int64_t> x1Stride;
    vector<int64_t> x1StorageShape;

    bool x2Null;
    vector<int64_t> x2Shape;
    aclDataType x2Type;
    aclFormat x2Format;
    vector<int64_t> x2Stride;
    vector<int64_t> x2StorageShape;
    int64_t x2ViewOffset;

    bool x1ScaleNull;
    vector<int64_t> x1ScaleShape;
    aclDataType x1ScaleType;
    aclFormat x1ScaleFormat;

    bool x2ScaleNull;
    vector<int64_t> x2ScaleShape;
    aclDataType x2ScaleType;
    aclFormat x2ScaleFormat;

    bool yScaleNull;
    vector<int64_t> yScaleShape;
    aclDataType yScaleType;
    aclFormat yScaleFormat;

    bool x1OffsetNull;
    vector<int64_t> x1OffsetShape;
    aclDataType x1OffsetType;
    aclFormat x1OffsetFormat;

    bool groupScaleNull;
    vector<int64_t> groupScaleShape;
    aclDataType groupScaleType;
    aclFormat groupScaleFormat;

    bool yOffsetNull;
    vector<int64_t> yOffsetShape;
    aclDataType yOffsetType;
    aclFormat yOffsetFormat;

    bool biasNull;
    vector<int64_t> biasShape;
    aclDataType biasType;
    aclFormat biasFormat;

    vector<int64_t> outShape;
    aclDataType outType;
    aclFormat outFormat;

    bool transposeX1;
    bool transposeX2;
    int64_t groupSize;
    aclnnStatus expectRet;
    bool checkRet;
};

static vector<QuantBatchMatmulWeightNzParam> GetParams()
{
    vector<QuantBatchMatmulWeightNzParam> params;
    string rootPath(ut_str::GetExeDirPath() + "../../../../");
    string casePath(rootPath + "matmul/quant_batch_matmul_v3/tests/ut/op_api/test_aclnn_quant_matmul_weight_nz.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        return params;
    }

    string line;
    bool skipHeader = true;
    constexpr size_t kExpectedCols = 50UL;
    while (std::getline(csvData, line)) {
        const string trimLine = Trim(line);
        if (trimLine.empty() || trimLine[0] == '#') {
            continue;
        }
        if (skipHeader) {
            skipHeader = false;
            continue;
        }
        vector<string> cols;
        SplitStr2Vec(line, ",", cols);
        if (cols.size() < kExpectedCols) {
            cols.resize(kExpectedCols);
        }
        size_t idx = 0UL;
        QuantBatchMatmulWeightNzParam p;
        p.caseName = Trim(cols[idx++]);
        p.arch = Trim(cols[idx++]);

        p.x1Shape = ParseInt64Vec(cols[idx++]);
        p.x1Type = ParseAclDataType(cols[idx++]);
        p.x1Format = ParseAclFormat(cols[idx++]);
        p.x1Stride = ParseInt64Vec(cols[idx++]);
        p.x1StorageShape = ParseInt64Vec(cols[idx++]);

        p.x2Null = ParseBool(cols[idx++]);
        p.x2Shape = ParseInt64Vec(cols[idx++]);
        p.x2Type = ParseAclDataType(cols[idx++]);
        p.x2Format = ParseAclFormat(cols[idx++]);
        p.x2Stride = ParseInt64Vec(cols[idx++]);
        p.x2StorageShape = ParseInt64Vec(cols[idx++]);

        p.x1ScaleNull = ParseBool(cols[idx++]);
        p.x1ScaleShape = ParseInt64Vec(cols[idx++]);
        p.x1ScaleType = ParseAclDataType(cols[idx++]);
        p.x1ScaleFormat = ParseAclFormat(cols[idx++]);

        p.x2ScaleNull = ParseBool(cols[idx++]);
        p.x2ScaleShape = ParseInt64Vec(cols[idx++]);
        p.x2ScaleType = ParseAclDataType(cols[idx++]);
        p.x2ScaleFormat = ParseAclFormat(cols[idx++]);

        p.yScaleNull = ParseBool(cols[idx++]);
        p.yScaleShape = ParseInt64Vec(cols[idx++]);
        p.yScaleType = ParseAclDataType(cols[idx++]);
        p.yScaleFormat = ParseAclFormat(cols[idx++]);

        p.x1OffsetNull = ParseBool(cols[idx++]);
        p.x1OffsetShape = ParseInt64Vec(cols[idx++]);
        p.x1OffsetType = ParseAclDataType(cols[idx++]);
        p.x1OffsetFormat = ParseAclFormat(cols[idx++]);

        p.groupScaleNull = ParseBool(cols[idx++]);
        p.groupScaleShape = ParseInt64Vec(cols[idx++]);
        p.groupScaleType = ParseAclDataType(cols[idx++]);
        p.groupScaleFormat = ParseAclFormat(cols[idx++]);

        p.yOffsetNull = ParseBool(cols[idx++]);
        p.yOffsetShape = ParseInt64Vec(cols[idx++]);
        p.yOffsetType = ParseAclDataType(cols[idx++]);
        p.yOffsetFormat = ParseAclFormat(cols[idx++]);

        p.biasNull = ParseBool(cols[idx++]);
        p.biasShape = ParseInt64Vec(cols[idx++]);
        p.biasType = ParseAclDataType(cols[idx++]);
        p.biasFormat = ParseAclFormat(cols[idx++]);

        p.outShape = ParseInt64Vec(cols[idx++]);
        p.outType = ParseAclDataType(cols[idx++]);
        p.outFormat = ParseAclFormat(cols[idx++]);

        p.transposeX1 = ParseBool(cols[idx++]);
        p.transposeX2 = ParseBool(cols[idx++]);
        p.groupSize = ParseInt64OrDefault(cols[idx++], 0);
        p.expectRet = ParseAclnnStatus(cols[idx++]);
        p.checkRet = ParseBool(cols[idx++]);
        p.x2ViewOffset = ParseInt64OrDefault(cols[idx++], 0);
        params.push_back(p);
    }
    return params;
}

class l2_QuantBatchMatmulWeightNz_test : public testing::TestWithParam<QuantBatchMatmulWeightNzParam> {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

static TensorDesc CreateTensorDesc(const vector<int64_t>& shape, aclDataType type, aclFormat format,
                                   const vector<int64_t>& stride = {}, const vector<int64_t>& storage = {})
{
    if (!storage.empty()) {
        return TensorDesc(shape, type, format, stride, 0, storage);
    }
    if (!stride.empty()) {
        return TensorDesc(shape, type, format, stride);
    }
    return TensorDesc(shape, type, format);
}

static aclnnStatus RunCaseWithMask(const QuantBatchMatmulWeightNzParam& param)
{
    TensorDesc x1Desc = CreateTensorDesc(param.x1Shape, param.x1Type, param.x1Format, param.x1Stride,
                                         param.x1StorageShape);
    TensorDesc x2Desc(param.x2Shape, param.x2Type, param.x2Format, param.x2Stride, param.x2ViewOffset,
                      param.x2StorageShape);
    TensorDesc x1ScaleDesc = CreateTensorDesc(param.x1ScaleShape, param.x1ScaleType, param.x1ScaleFormat);
    TensorDesc x2ScaleDesc = CreateTensorDesc(param.x2ScaleShape, param.x2ScaleType, param.x2ScaleFormat);
    TensorDesc yScaleDesc = CreateTensorDesc(param.yScaleShape, param.yScaleType, param.yScaleFormat);
    TensorDesc x1OffsetDesc = CreateTensorDesc(param.x1OffsetShape, param.x1OffsetType, param.x1OffsetFormat);
    TensorDesc groupScaleDesc = CreateTensorDesc(param.groupScaleShape, param.groupScaleType, param.groupScaleFormat);
    TensorDesc yOffsetDesc = CreateTensorDesc(param.yOffsetShape, param.yOffsetType, param.yOffsetFormat);
    TensorDesc biasDesc = CreateTensorDesc(param.biasShape, param.biasType, param.biasFormat);
    TensorDesc outDesc = CreateTensorDesc(param.outShape, param.outType, param.outFormat);

    uint64_t workspace_size = 0;
    const uint32_t mask = (static_cast<uint32_t>(param.x2Null) << 7U) |
                          (static_cast<uint32_t>(param.x1ScaleNull) << 6U) |
                          (static_cast<uint32_t>(param.x2ScaleNull) << 5U) |
                          (static_cast<uint32_t>(param.yScaleNull) << 4U) |
                          (static_cast<uint32_t>(param.x1OffsetNull) << 3U) |
                          (static_cast<uint32_t>(param.groupScaleNull) << 2U) |
                          (static_cast<uint32_t>(param.yOffsetNull) << 1U) | static_cast<uint32_t>(param.biasNull);

    switch (mask) {
        case 15U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, yScaleDesc, nullptr, nullptr, nullptr,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 29U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, yOffsetDesc,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 30U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                      biasDesc, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 31U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 78U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, yScaleDesc, nullptr, nullptr, nullptr,
                                      biasDesc, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 79U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, yScaleDesc, nullptr, nullptr, nullptr,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 87U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, x1OffsetDesc, nullptr, nullptr,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 27U: { // per-token 场景非空 x2Offset 应被首段拒绝
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, groupScaleDesc,
                                      nullptr, nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 93U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, yOffsetDesc,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 94U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                      biasDesc, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 95U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 111U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, nullptr, yScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                      param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 127U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, x2Desc, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 159U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, nullptr, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        case 223U: {
            auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Desc, nullptr, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, param.transposeX1, param.transposeX2, param.groupSize),
                                OUTPUT(outDesc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        default:
            ADD_FAILURE() << "Unsupported optional-input mask for case: " << param.caseName << ", mask=" << mask;
            return ACLNN_ERR_PARAM_INVALID;
    }
}

TEST_P(l2_QuantBatchMatmulWeightNz_test, QuantBatchMatmulWeightNzFromCsv)
{
    const auto& param = GetParam();
    std::unique_ptr<op::NpuArchManager> archManager;
    if (param.arch == "DAV_3510") {
        archManager = std::make_unique<op::NpuArchManager>(Ops::Base::DAV_3510);
    } else if (param.arch == "DAV_9201") {
        archManager = std::make_unique<op::NpuArchManager>(Ops::Base::DAV_9201);
    } else if (param.arch == "DAV_9202") {
        archManager = std::make_unique<op::NpuArchManager>(Ops::Base::DAV_9202);
    }

    const aclnnStatus aclRet = RunCaseWithMask(param);
    if (param.checkRet) {
        EXPECT_EQ(aclRet, param.expectRet);
    }
}

static aclnnStatus RunInt8WeightNzScaleShapeCase(const std::vector<int64_t>& x1ScaleShape,
                                                 const std::vector<int64_t>& x2ScaleShape, uint64_t& workspaceSize,
                                                 bool x1ScaleIsNull = false)
{
    TensorDesc x1Desc({128, 128}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2Desc({128, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 8, 16, 32});
    TensorDesc x1ScaleDesc(x1ScaleShape, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2ScaleDesc(x2ScaleShape, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc outDesc({128, 256}, ACL_BF16, ACL_FORMAT_ND);

    if (x1ScaleIsNull) {
        auto ut = OP_API_UT(
            aclnnQuantMatmulWeightNz,
            INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
            OUTPUT(outDesc));
        return ut.TestGetWorkspaceSize(&workspaceSize);
    }
    auto ut = OP_API_UT(
        aclnnQuantMatmulWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
        OUTPUT(outDesc));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST(QuantBatchMatmulWeightNzError, RejectsInt8UnsupportedScaleShapesBeforeTiling)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> scaleShapes = {
        {{128, 1}, {1, 2}}, {{128, 1}, {256}}, {{128}, {1, 2}}, {{7}, {256}}, {{128}, {7}},
    };

    for (const auto& [x1ScaleShape, x2ScaleShape] : scaleShapes) {
        uint64_t workspaceSize = 0;
        const aclnnStatus ret = RunInt8WeightNzScaleShapeCase(x1ScaleShape, x2ScaleShape, workspaceSize);
        EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(ret, 161002);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

TEST(QuantBatchMatmulWeightNzCompatibility, KeepsLegacyTwoDimensionalX2ScaleOutsideDAV3510)
{
    op::NpuArchManager archManager(NpuArch::DAV_2201);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(RunInt8WeightNzScaleShapeCase({128}, {1, 256}, workspaceSize), ACLNN_SUCCESS);

    workspaceSize = 0;
    EXPECT_EQ(RunInt8WeightNzScaleShapeCase({}, {1, 256}, workspaceSize, true), ACLNN_SUCCESS);
}

TEST(QuantBatchMatmulWeightNzError, RejectsNonMsdUint64ScaleWithPertokenFp16OnA2A3)
{
    for (const auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SCOPED_TRACE(static_cast<int>(soc));
        op::NpuArchManager archManager(NpuArch::DAV_2201);
        op::SocVersionManager versionManager(soc);

        TensorDesc x1Int4Desc({16, 64}, ACL_INT4, ACL_FORMAT_ND);
        TensorDesc x2Int4Desc({64, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 4, 16, 64});
        TensorDesc x1ScaleDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc x2ScaleDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
        TensorDesc biasDesc({64}, ACL_INT32, ACL_FORMAT_ND);
        TensorDesc outDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

        uint64_t workspaceSize = 0;
        auto utInt4NoBias = OP_API_UT(aclnnQuantMatmulWeightNz,
                                      INPUT(x1Int4Desc, x2Int4Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr,
                                            nullptr, nullptr, false, false, 0),
                                      OUTPUT(outDesc));
        aclnnStatus ret = utInt4NoBias.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(workspaceSize, 0U);

        workspaceSize = 0;
        auto utInt4WithBias = OP_API_UT(aclnnQuantMatmulWeightNz,
                                        INPUT(x1Int4Desc, x2Int4Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr,
                                              nullptr, nullptr, biasDesc, false, false, 0),
                                        OUTPUT(outDesc));
        ret = utInt4WithBias.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(workspaceSize, 0U);

        TensorDesc x1Int8Desc({16, 64}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2Int8Desc({64, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 4, 16, 32});
        workspaceSize = 0;
        auto utInt8 = OP_API_UT(aclnnQuantMatmulWeightNz,
                                INPUT(x1Int8Desc, x2Int8Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, false, false, 0),
                                OUTPUT(outDesc));
        ret = utInt8.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(workspaceSize, 0U);

        TensorDesc x2ScaleFp32Desc({64}, ACL_FLOAT, ACL_FORMAT_ND);
        workspaceSize = 0;
        auto utInt8Fp32 = OP_API_UT(aclnnQuantMatmulWeightNz,
                                    INPUT(x1Int8Desc, x2Int8Desc, x1ScaleDesc, x2ScaleFp32Desc, nullptr, nullptr,
                                          nullptr, nullptr, nullptr, false, false, 0),
                                    OUTPUT(outDesc));
        EXPECT_EQ(utInt8Fp32.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST(QuantBatchMatmulWeightNzCompatibility, AllowsValidInt4AndA8W4MsdFp16CombinationsOnA2A3)
{
    for (const auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SCOPED_TRACE(static_cast<int>(soc));
        op::NpuArchManager archManager(NpuArch::DAV_2201);
        op::SocVersionManager versionManager(soc);

        TensorDesc x1Int4Desc({16, 64}, ACL_INT4, ACL_FORMAT_ND);
        TensorDesc x2Int4Desc({64, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 4, 16, 64});
        TensorDesc x1ScaleDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc x2ScaleU64Desc({64}, ACL_UINT64, ACL_FORMAT_ND);
        TensorDesc x2ScaleFp32Desc({64}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc outDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

        uint64_t workspaceSize = 0;
        auto utStaticU64 = OP_API_UT(aclnnQuantMatmulWeightNz,
                                     INPUT(x1Int4Desc, x2Int4Desc, nullptr, x2ScaleU64Desc, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, false, false, 0),
                                     OUTPUT(outDesc));
        EXPECT_EQ(utStaticU64.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);

        workspaceSize = 0;
        auto utPertokenFp32 = OP_API_UT(aclnnQuantMatmulWeightNz,
                                        INPUT(x1Int4Desc, x2Int4Desc, x1ScaleDesc, x2ScaleFp32Desc, nullptr, nullptr,
                                              nullptr, nullptr, nullptr, false, false, 0),
                                        OUTPUT(outDesc));
        EXPECT_EQ(utPertokenFp32.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);

        TensorDesc x1MsdDesc({16, 64}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2MsdDesc({64, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 4, 16, 8});
        TensorDesc yOffsetDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
        workspaceSize = 0;
        auto utMsd = OP_API_UT(aclnnQuantMatmulWeightNz,
                               INPUT(x1MsdDesc, x2MsdDesc, x1ScaleDesc, x2ScaleU64Desc, nullptr, nullptr, nullptr,
                                     yOffsetDesc, nullptr, false, false, 0),
                               OUTPUT(outDesc));
        EXPECT_EQ(utMsd.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST(QuantBatchMatmulWeightNzEmptyTensor, ZeroNReturnsEmptyOutputWithoutWorkspace)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const std::vector<std::pair<bool, bool>> transposeCases = {
        {false, false},
        {false, true},
        {true, false},
        {true, true},
    };
    for (const auto& [transposeX1, transposeX2] : transposeCases) {
        for (bool batched : {false, true}) {
            std::vector<int64_t> x1Shape = transposeX1 ? std::vector<int64_t>{32, 4} : std::vector<int64_t>{4, 32};
            std::vector<int64_t> x2Shape = transposeX2 ? std::vector<int64_t>{0, 32} : std::vector<int64_t>{32, 0};
            std::vector<int64_t> x2StorageShape = transposeX2 ? std::vector<int64_t>{1, 0, 16, 32} :
                                                                std::vector<int64_t>{0, 2, 16, 32};
            std::vector<int64_t> outShape = {4, 0};
            if (batched) {
                for (auto* shape : {&x1Shape, &x2Shape, &x2StorageShape, &outShape}) {
                    shape->insert(shape->begin(), 2);
                }
            }
            for (int64_t scaleSize : {0, 1}) {
                SCOPED_TRACE(testing::Message() << "transposeX1=" << transposeX1 << ", transposeX2=" << transposeX2
                                                << ", batched=" << batched << ", scaleSize=" << scaleSize);
                TensorDesc x1Desc(x1Shape, ACL_INT8, ACL_FORMAT_ND);
                TensorDesc x2Desc(x2Shape, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, x2StorageShape);
                TensorDesc x2ScaleDesc({scaleSize}, ACL_UINT64, ACL_FORMAT_ND);
                TensorDesc outDesc(outShape, ACL_BF16, ACL_FORMAT_ND);
                auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                    INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, transposeX1, transposeX2, 0),
                                    OUTPUT(outDesc));
                uint64_t workspaceSize = 1;
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
                EXPECT_EQ(workspaceSize, 0U);
            }
        }
    }
}

TEST(QuantBatchMatmulWeightNzEmptyTensor, RejectsZeroNOutsideDAV3510)
{
    op::NpuArchManager archManager(NpuArch::DAV_2201);
    TensorDesc x1Desc({4, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2Desc({32, 0}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {0, 2, 16, 32});
    TensorDesc x2ScaleDesc({1}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc outDesc({4, 0}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulWeightNz,
        INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
        OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST(QuantBatchMatmulWeightNzEmptyTensor, RejectsZeroKWithNonEmptyOutput)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1Desc({4, 0}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2Desc({0, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 0, 16, 32});
    TensorDesc x2ScaleDesc({1}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc outDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulWeightNz,
        INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
        OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST(QuantBatchMatmulWeightNzEmptyTensor, Arch92Hif4ZeroMReturnsEmptyOutputWithoutWorkspace)
{
    for (const auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        SCOPED_TRACE(static_cast<int>(arch));
        op::NpuArchManager archManager(arch);
        TensorDesc x1Desc({0, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
        TensorDesc x2Desc({256, 32}, ACL_HIFLOAT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 16, 16, 64});
        TensorDesc x1ScaleDesc({0, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
        TensorDesc x2ScaleDesc({4, 32, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
        TensorDesc outDesc({0, 32}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  false, false, 4295032896LL),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

TEST(QuantBatchMatmulWeightNzEmptyTensor, Arch92Hif4ZeroNReturnsEmptyOutputWithoutWorkspace)
{
    for (const auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        SCOPED_TRACE(static_cast<int>(arch));
        op::NpuArchManager archManager(arch);
        TensorDesc x1Desc({4, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
        TensorDesc x2Desc({256, 0}, ACL_HIFLOAT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {0, 16, 16, 64});
        TensorDesc x1ScaleDesc({4, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
        TensorDesc x2ScaleDesc({4, 0, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
        TensorDesc outDesc({4, 0}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  false, false, 4295032896LL),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0U);
    }
}

TEST(QuantBatchMatmulWeightNzEmptyTensor, Arch92Hif4RejectsZeroK)
{
    for (const auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        SCOPED_TRACE(static_cast<int>(arch));
        op::NpuArchManager archManager(arch);
        TensorDesc x1Desc({4, 0}, ACL_HIFLOAT4, ACL_FORMAT_ND);
        TensorDesc x2Desc({0, 64}, ACL_HIFLOAT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 0, 16, 64});
        TensorDesc x1ScaleDesc({4, 0, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
        TensorDesc x2ScaleDesc({0, 64, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
        TensorDesc outDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  false, false, 4295032896LL),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_NE(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST(QuantMatmulWeightNzBroadcastBatch, SharedActivationAndScaleUseSingletonWorkspace)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t MX_GROUP_SIZE = 0x0001'0001'0020; // 16-bit M, N, K fields for (1, 1, 32).
    // For B=4, M=32, K=256, N=128, NZ stores [B, N/32, K/16, 16, 32] and MX stores K/32 scales in pairs.
    const TensorDesc weight({4, 256, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 4, 16, 16, 32});
    const TensorDesc weightScale({4, 4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc out({4, 32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto query = [MX_GROUP_SIZE, &weightScale, &out](int64_t batch, int64_t scaleBatch, const TensorDesc& x2,
                                                     uint64_t& workspace, bool torchFormats = false) {
        const TensorDesc x1({batch, 32, 256}, ACL_FLOAT8_E4M3FN, torchFormats ? ACL_FORMAT_NCL : ACL_FORMAT_ND,
                            {0, 256, 1}, 0, {1, 32, 256});
        const TensorDesc x1Scale({scaleBatch, 32, 4, 2}, ACL_FLOAT8_E8M0,
                                 torchFormats ? ACL_FORMAT_NCHW : ACL_FORMAT_ND, {0, 8, 2, 1}, 0, {1, 32, 4, 2});
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1, x2, x1Scale, weightScale, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                                  false, MX_GROUP_SIZE),
                            OUTPUT(out));
        return ut.TestGetWorkspaceSize(&workspace);
    };
    uint64_t expanded = 0;
    uint64_t singleton = 0;
    for (bool torchFormats : {false, true}) {
        SCOPED_TRACE(torchFormats);
        ASSERT_EQ(query(4, 4, weight, expanded, torchFormats), ACLNN_SUCCESS);
        ASSERT_EQ(query(1, 1, weight, singleton, torchFormats), ACLNN_SUCCESS);
        EXPECT_EQ(expanded, singleton);
    }
    EXPECT_EQ(query(4, 1, weight, expanded), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc compactWeight({4, 256, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {0, 128, 1}, 0,
                                   {1, 4, 16, 16, 32});
    EXPECT_EQ(query(4, 4, compactWeight, expanded), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantBatchMatmulWeightNzScaleStorage, ModifyScaleStorageShapeNormal)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1Desc({1, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2Desc({8, 128}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {1, 8}, 0, {2, 8, 16, 4});
    TensorDesc x1ScaleDesc({1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {}, 0, {2});
    TensorDesc x2ScaleDesc({128, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {}, 0, {256});
    TensorDesc outDesc({1, 128}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 32),
        OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST(QuantBatchMatmulWeightNzScaleStorage, ModifyScaleStorageShapeIllegal)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1Desc({1, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2Desc({8, 128}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {1, 8}, 0, {2, 8, 16, 4});
    TensorDesc x1ScaleDesc({1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {}, 0, {2});
    TensorDesc x2ScaleDesc({128, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {}, 0, {255});
    TensorDesc outDesc({1, 128}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnQuantMatmulWeightNz,
        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 32),
        OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

enum class Arch92S8S4ExtraInput { NONE, X2_OFFSET, Y_SCALE, BIAS };

struct Arch92S8S4Param {
    string caseName;
    int64_t k;
    int64_t groupSize;
    vector<int64_t> x1ScaleShape;
    aclDataType x1ScaleType;
    vector<int64_t> x2ScaleShape;
    Arch92S8S4ExtraInput extraInput;
    aclnnStatus expectRet;
};

static vector<Arch92S8S4Param> GetArch92S8S4Params()
{
    using ExtraInput = Arch92S8S4ExtraInput;
    return {
        {"Valid", 128, 64, {16, 1}, ACL_FLOAT, {2, 64}, ExtraInput::NONE, ACLNN_SUCCESS},
        {"RejectsEmptyX2Offset", 128, 64, {16, 1}, ACL_FLOAT, {2, 64}, ExtraInput::X2_OFFSET, ACLNN_ERR_PARAM_INVALID},
        {"RejectsX1ScaleDtype", 128, 64, {16, 1}, ACL_FLOAT16, {2, 64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsGroupSize32", 128, 32, {16, 1}, ACL_FLOAT, {2, 64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsYScale", 128, 64, {16, 1}, ACL_FLOAT, {2, 64}, ExtraInput::Y_SCALE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsX1ScaleRank1", 128, 64, {16}, ACL_FLOAT, {2, 64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsX2ScaleRank1", 128, 64, {16, 1}, ACL_FLOAT, {64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsEmptyX1Scale", 128, 64, {0, 1}, ACL_FLOAT, {2, 64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsBias", 128, 64, {16, 1}, ACL_FLOAT, {2, 64}, ExtraInput::BIAS, ACLNN_ERR_PARAM_INVALID},
        {"RejectsX1ScaleShape", 128, 64, {16, 2}, ACL_FLOAT, {2, 64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsX2ScaleShape", 128, 64, {16, 1}, ACL_FLOAT, {3, 64}, ExtraInput::NONE, ACLNN_ERR_PARAM_INVALID},
        {"RejectsKNotDivisibleByGroupSize",
         192,
         128,
         {16, 1},
         ACL_FLOAT,
         {2, 64},
         ExtraInput::NONE,
         ACLNN_ERR_PARAM_INVALID},
    };
}

class l2_QuantBatchMatmulWeightNzArch92S8S4_test : public testing::TestWithParam<Arch92S8S4Param> {};

TEST_P(l2_QuantBatchMatmulWeightNzArch92S8S4_test, GetWorkspaceSize)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    const auto& param = GetParam();
    TensorDesc x1Desc({16, param.k}, ACL_INT8, ACL_FORMAT_ND);
    // Non-transposed [K, N] uses [N1, K1, K0, N0]; N0=64 and K0=16.
    TensorDesc x2Desc({param.k, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, param.k / 16, 16, 64});
    TensorDesc x1ScaleDesc(param.x1ScaleShape, param.x1ScaleType, ACL_FORMAT_ND);
    TensorDesc x2ScaleDesc(param.x2ScaleShape, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2OffsetDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc yScaleDesc({1, 64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc biasDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc outDesc({16, 64}, ACL_BF16, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;

    const auto runCase = [&]() -> aclnnStatus {
        switch (param.extraInput) {
            case Arch92S8S4ExtraInput::X2_OFFSET: {
                auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                    INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, x2OffsetDesc,
                                          nullptr, nullptr, false, false, param.groupSize),
                                    OUTPUT(outDesc));
                return ut.TestGetWorkspaceSize(&workspaceSize);
            }
            case Arch92S8S4ExtraInput::Y_SCALE: {
                auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                    INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, yScaleDesc, nullptr, nullptr,
                                          nullptr, nullptr, false, false, param.groupSize),
                                    OUTPUT(outDesc));
                return ut.TestGetWorkspaceSize(&workspaceSize);
            }
            case Arch92S8S4ExtraInput::BIAS: {
                auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                    INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                          biasDesc, false, false, param.groupSize),
                                    OUTPUT(outDesc));
                return ut.TestGetWorkspaceSize(&workspaceSize);
            }
            case Arch92S8S4ExtraInput::NONE: {
                auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                                    INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, false, false, param.groupSize),
                                    OUTPUT(outDesc));
                return ut.TestGetWorkspaceSize(&workspaceSize);
            }
        }
        ADD_FAILURE() << "Unknown optional input for case: " << param.caseName;
        return ACLNN_ERR_PARAM_INVALID;
    };

    EXPECT_EQ(runCase(), param.expectRet);
    if (param.expectRet != ACLNN_SUCCESS) {
        EXPECT_EQ(workspaceSize, 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(Arch92S8S4, l2_QuantBatchMatmulWeightNzArch92S8S4_test,
                         testing::ValuesIn(GetArch92S8S4Params()),
                         [](const testing::TestParamInfo<Arch92S8S4Param>& info) { return info.param.caseName; });

INSTANTIATE_TEST_SUITE_P(QuantBatchMatmulWeightNz, l2_QuantBatchMatmulWeightNz_test, testing::ValuesIn(GetParams()));

constexpr bool kNoTranspose = false;
constexpr int64_t kUngroupedQuantGroupSize = 0;
constexpr int64_t kX2ViewOffset = 0;

TEST(QuantBatchMatmulWeightNzStorageShape, InnerAxisSwappedStorageRejectedOnDav2201)
{
    // Issue 11741 S1a: x1 INT8[M, K] ND, x2 INT8[K, N] FRACTAL_NZ, x2Scale UINT64[N], out FLOAT16[M, N].
    constexpr int64_t kActivationM = 8;
    constexpr int64_t kSharedK = 32;
    constexpr int64_t kWeightN = 32;
    constexpr int64_t kContiguousInnerStride = 1;
    // INT8 NZ layout is [N1, K1, 16, K0]; N1 = ceil(N / K0) and K1 = ceil(K / 16).
    constexpr int64_t kNzK0Value = 32;
    constexpr int64_t kNzPenultimateDim = 16;
    constexpr int64_t kNzN1 = (kWeightN + kNzK0Value - 1) / kNzK0Value;
    constexpr int64_t kNzK1 = (kSharedK + kNzPenultimateDim - 1) / kNzPenultimateDim;
    // Legal storage matches the derived NZ shape axis by axis.
    const std::vector<int64_t> legalStorage = {kNzN1, kNzK1, kNzPenultimateDim, kNzK0Value};
    // Wrong-axis storage keeps element count, rank and the K1 axis, swapping only the 16/32 inner axes.
    const std::vector<int64_t> innerAxisSwappedStorage = {kNzN1, kNzK1, kNzK0Value, kNzPenultimateDim};
    constexpr int kAclnnErrParamInvalidCode = 161002;

    op::NpuArchManager archManager(NpuArch::DAV_2201);

    const TensorDesc x1Desc({kActivationM, kSharedK}, ACL_INT8, ACL_FORMAT_ND, {kSharedK, kContiguousInnerStride});
    const TensorDesc x2ScaleDesc({kWeightN}, ACL_UINT64, ACL_FORMAT_ND, {kContiguousInnerStride});
    const TensorDesc outDesc({kActivationM, kWeightN}, ACL_FLOAT16, ACL_FORMAT_ND, {kWeightN, kContiguousInnerStride});

    const auto queryWorkspaceSize = [&](const std::vector<int64_t>& x2StorageShape) -> aclnnStatus {
        const TensorDesc x2Desc({kSharedK, kWeightN}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ,
                                {kWeightN, kContiguousInnerStride}, kX2ViewOffset, x2StorageShape);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  kNoTranspose, kNoTranspose, kUngroupedQuantGroupSize),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    EXPECT_EQ(queryWorkspaceSize(legalStorage), ACLNN_SUCCESS);
    EXPECT_EQ(queryWorkspaceSize(innerAxisSwappedStorage), kAclnnErrParamInvalidCode);
}

TEST(QuantBatchMatmulWeightNzStorageShape, AxisMismatchRejectedForTwoDimWeightOnDav2201)
{
    // Issue 11741 S1b group A: same descriptors as S1a, only the x2 storage differs.
    constexpr int64_t kActivationM = 8;
    constexpr int64_t kSharedK = 32;
    constexpr int64_t kWeightN = 32;
    constexpr int64_t kContiguousInnerStride = 1;
    constexpr int64_t kNzK0Value = 32;
    constexpr int64_t kNzPenultimateDim = 16;
    constexpr int64_t kNzK1 = (kSharedK + kNzPenultimateDim - 1) / kNzPenultimateDim;
    constexpr int kAclnnErrParamInvalidCode = 161002;

    // Repro cases: element count, rank and the K1 axis stay, other axes differ from the derived NZ shape.
    constexpr int64_t kA2OuterBlocks = 2;
    constexpr int64_t kA3OuterBlocks = 4;
    constexpr int64_t kA3InnerDim = 8;
    const std::vector<int64_t> a2Storage = {kA2OuterBlocks, kNzK1, kNzPenultimateDim, kNzPenultimateDim};
    const std::vector<int64_t> a3Storage = {kA3OuterBlocks, kNzK1, kNzPenultimateDim, kA3InnerDim};
    // Guard-only cases: the K1 axis or the rank already differs, so the baseline rejects them as well.
    // They are regression guards and are not repro evidence for this defect.
    constexpr int64_t kA4OuterBlocks = 2;
    constexpr int64_t kA4InnerBlocks = 1;
    const std::vector<int64_t> a4Storage = {kA4OuterBlocks, kA4InnerBlocks, kNzPenultimateDim, kNzK0Value};
    const std::vector<int64_t> a5Storage = {kSharedK, kWeightN};

    op::NpuArchManager archManager(NpuArch::DAV_2201);

    const TensorDesc x1Desc({kActivationM, kSharedK}, ACL_INT8, ACL_FORMAT_ND, {kSharedK, kContiguousInnerStride});
    const TensorDesc x2ScaleDesc({kWeightN}, ACL_UINT64, ACL_FORMAT_ND, {kContiguousInnerStride});
    const TensorDesc outDesc({kActivationM, kWeightN}, ACL_FLOAT16, ACL_FORMAT_ND, {kWeightN, kContiguousInnerStride});

    const auto queryWorkspaceSize = [&](const std::vector<int64_t>& x2StorageShape) -> aclnnStatus {
        const TensorDesc x2Desc({kSharedK, kWeightN}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ,
                                {kWeightN, kContiguousInnerStride}, kX2ViewOffset, x2StorageShape);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  kNoTranspose, kNoTranspose, kUngroupedQuantGroupSize),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    EXPECT_EQ(queryWorkspaceSize(a2Storage), kAclnnErrParamInvalidCode);
    EXPECT_EQ(queryWorkspaceSize(a3Storage), kAclnnErrParamInvalidCode);
    EXPECT_EQ(queryWorkspaceSize(a4Storage), kAclnnErrParamInvalidCode);
    EXPECT_EQ(queryWorkspaceSize(a5Storage), kAclnnErrParamInvalidCode);
}

TEST(QuantBatchMatmulWeightNzStorageShape, AxisMismatchRejectedForBatchedWeightOnDav2201)
{
    // Issue 11741 S1b group B: batched x2 view, x1 and out carry the same batch dimension.
    constexpr int64_t kBatch = 2;
    constexpr int64_t kActivationM = 4;
    constexpr int64_t kSharedK = 32;
    constexpr int64_t kWeightN = 96;
    constexpr int64_t kContiguousInnerStride = 1;
    constexpr int64_t kNzK0Value = 32;
    constexpr int64_t kNzPenultimateDim = 16;
    constexpr int64_t kNzN1 = (kWeightN + kNzK0Value - 1) / kNzK0Value;
    constexpr int64_t kNzK1 = (kSharedK + kNzPenultimateDim - 1) / kNzPenultimateDim;
    constexpr int kAclnnErrParamInvalidCode = 161002;

    // Legal storage: [batch, N1, K1, 16, K0], axis by axis equal to the derived NZ shape.
    const std::vector<int64_t> b0Storage = {kBatch, kNzN1, kNzK1, kNzPenultimateDim, kNzK0Value};
    // Repro cases: element count, rank and the K1 axis stay, other axes differ from the derived NZ shape.
    const std::vector<int64_t> b1Storage = {kBatch, kNzN1, kNzK1, kNzK0Value, kNzPenultimateDim};
    constexpr int64_t kB2BatchAxis = 3;
    constexpr int64_t kB2OuterBlocks = 2;
    const std::vector<int64_t> b2Storage = {kB2BatchAxis, kB2OuterBlocks, kNzK1, kNzPenultimateDim, kNzK0Value};
    // Guard-only case: the K1 axis already differs, so the baseline rejects it as well.
    // It is a regression guard and is not repro evidence for this defect.
    constexpr int64_t kB3InnerBlocks = 3;
    const std::vector<int64_t> b3Storage = {kBatch, kNzK1, kB3InnerBlocks, kNzPenultimateDim, kNzK0Value};

    op::NpuArchManager archManager(NpuArch::DAV_2201);

    const TensorDesc x1Desc({kBatch, kActivationM, kSharedK}, ACL_INT8, ACL_FORMAT_ND,
                            {kActivationM * kSharedK, kSharedK, kContiguousInnerStride});
    const TensorDesc x2ScaleDesc({kWeightN}, ACL_UINT64, ACL_FORMAT_ND);
    const TensorDesc outDesc({kBatch, kActivationM, kWeightN}, ACL_FLOAT16, ACL_FORMAT_ND,
                             {kActivationM * kWeightN, kWeightN, kContiguousInnerStride});

    const auto queryWorkspaceSize = [&](const std::vector<int64_t>& x2StorageShape) -> aclnnStatus {
        const TensorDesc x2Desc({kBatch, kSharedK, kWeightN}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ,
                                {kSharedK * kWeightN, kWeightN, kContiguousInnerStride}, kX2ViewOffset, x2StorageShape);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  kNoTranspose, kNoTranspose, kUngroupedQuantGroupSize),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    EXPECT_EQ(queryWorkspaceSize(b0Storage), ACLNN_SUCCESS);
    EXPECT_EQ(queryWorkspaceSize(b1Storage), kAclnnErrParamInvalidCode);
    EXPECT_EQ(queryWorkspaceSize(b2Storage), kAclnnErrParamInvalidCode);
    EXPECT_EQ(queryWorkspaceSize(b3Storage), kAclnnErrParamInvalidCode);
}

TEST(QuantBatchMatmulWeightNzStorageShape, AxisMismatchRejectedOnDav3510)
{
    // Issue 11741 S1b group C: per-tensor x2Scale with BF16 out, legal on DAV_3510 only.
    constexpr int64_t kActivationM = 4;
    constexpr int64_t kSharedK = 32;
    constexpr int64_t kWeightN = 64;
    constexpr int64_t kContiguousInnerStride = 1;
    constexpr int64_t kPerTensorScaleElements = 1;
    constexpr int64_t kNzK0Value = 32;
    constexpr int64_t kNzPenultimateDim = 16;
    constexpr int64_t kNzN1 = (kWeightN + kNzK0Value - 1) / kNzK0Value;
    constexpr int64_t kNzK1 = (kSharedK + kNzPenultimateDim - 1) / kNzPenultimateDim;
    constexpr int kAclnnErrParamInvalidCode = 161002;

    // Legal storage: [N1, K1, 16, K0], axis by axis equal to the derived NZ shape.
    const std::vector<int64_t> c0Storage = {kNzN1, kNzK1, kNzPenultimateDim, kNzK0Value};
    // Repro case: element count, rank and the K1 axis stay, only the inner axes are swapped.
    const std::vector<int64_t> c1Storage = {kNzN1, kNzK1, kNzK0Value, kNzPenultimateDim};

    op::NpuArchManager archManager(Ops::Base::DAV_3510);

    const TensorDesc x1Desc({kActivationM, kSharedK}, ACL_INT8, ACL_FORMAT_ND, {kSharedK, kContiguousInnerStride});
    const TensorDesc x2ScaleDesc({kPerTensorScaleElements}, ACL_UINT64, ACL_FORMAT_ND);
    const TensorDesc outDesc({kActivationM, kWeightN}, ACL_BF16, ACL_FORMAT_ND, {kWeightN, kContiguousInnerStride});

    const auto queryWorkspaceSize = [&](const std::vector<int64_t>& x2StorageShape) -> aclnnStatus {
        const TensorDesc x2Desc({kSharedK, kWeightN}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ,
                                {kWeightN, kContiguousInnerStride}, kX2ViewOffset, x2StorageShape);
        auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                            INPUT(x1Desc, x2Desc, nullptr, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  kNoTranspose, kNoTranspose, kUngroupedQuantGroupSize),
                            OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    EXPECT_EQ(queryWorkspaceSize(c0Storage), ACLNN_SUCCESS);
    EXPECT_EQ(queryWorkspaceSize(c1Storage), kAclnnErrParamInvalidCode);
}

TEST(QuantBatchMatmulWeightNzStorageShape, PackedFourBitC0_32StorageAcceptedOnDav3510)
{
    // Issue 11741 S3: packed 4-bit storage {4,4,16,32} equals the derived NZ shape {2,4,16,64} under the named
    // C0_32 to C0_64 normalization, which halves the outer block axis and doubles the inner C0 axis.
    constexpr int64_t kActivationM = 16;
    constexpr int64_t kSharedK = 64;
    constexpr int64_t kWeightN = 128;
    constexpr int64_t kNzPenultimateDim = 16;
    constexpr int64_t kNzK1 = (kSharedK + kNzPenultimateDim - 1) / kNzPenultimateDim;
    constexpr int64_t kPackedC0Value = 32;
    constexpr int64_t kPackedOuterBlocks = (kWeightN + kPackedC0Value - 1) / kPackedC0Value;
    constexpr int64_t kMxScalePairDim = 2;
    constexpr int64_t kX1ScaleGroupDim = 1;
    constexpr int64_t kX2ScaleGroupDim = 1;
    constexpr int64_t kMxGroupSize = 32;

    const std::vector<int64_t> packedStorage = {kPackedOuterBlocks, kNzK1, kNzPenultimateDim, kPackedC0Value};

    op::NpuArchManager archManager(Ops::Base::DAV_3510);

    const TensorDesc x1Desc({kActivationM, kSharedK}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    const TensorDesc x1ScaleDesc({kActivationM, kX1ScaleGroupDim, kMxScalePairDim}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc x2ScaleDesc({kX2ScaleGroupDim, kWeightN, kMxScalePairDim}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc outDesc({kActivationM, kWeightN}, ACL_BF16, ACL_FORMAT_ND);
    const TensorDesc x2Desc({kSharedK, kWeightN}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {}, kX2ViewOffset,
                            packedStorage);

    auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              kNoTranspose, kNoTranspose, kMxGroupSize),
                        OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

constexpr int64_t kMxA8W4K = 128;
constexpr int64_t kMxA8W4N = 64;
constexpr int64_t kMxA8W4NzC0 = 32;
constexpr int64_t kMxA8W4NzBlockRows = 16;

static aclnnStatus QueryDav3510MxA8W4BiasFp16WorkspaceSize(const std::vector<int64_t>& x2StorageShape)
{
    // Match the DAV_3510 MX A8W4 FP16 bias and output case in the CSV.
    constexpr int64_t kActivationM = 16;
    constexpr int64_t kMxScalePairDim = 2;
    constexpr int64_t kScaleGroupDim = 2;
    constexpr int64_t kBiasLeadingDim = 1;
    constexpr int64_t kMxGroupSize = 32;
    constexpr bool kTransposeX2 = true;

    op::NpuArchManager archManager(Ops::Base::DAV_3510);

    const TensorDesc x1Desc({kActivationM, kMxA8W4K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc x1ScaleDesc({kActivationM, kScaleGroupDim, kMxScalePairDim}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc x2ScaleDesc({kMxA8W4N, kScaleGroupDim, kMxScalePairDim}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc biasDesc({kBiasLeadingDim, kMxA8W4N}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc outDesc({kActivationM, kMxA8W4N}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc x2Desc({kMxA8W4N, kMxA8W4K}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {}, kX2ViewOffset,
                            x2StorageShape);

    auto ut = OP_API_UT(aclnnQuantMatmulWeightNz,
                        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, nullptr, nullptr, nullptr, nullptr, biasDesc,
                              kNoTranspose, kTransposeX2, kMxGroupSize),
                        OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST(QuantBatchMatmulWeightNzStorageShape, BlockAxisMismatchRejectedForPackedFourBitOnDav3510)
{
    // Storage {2,8,16,32} has different block axes from the derived NZ shape {4,4,16,32}.
    constexpr int64_t kMismatchOuterBlocks = 2;
    constexpr int64_t kMismatchInnerBlocks = 8;
    const std::vector<int64_t> blockAxisMismatchStorage = {kMismatchOuterBlocks, kMismatchInnerBlocks,
                                                           kMxA8W4NzBlockRows, kMxA8W4NzC0};

    EXPECT_EQ(QueryDav3510MxA8W4BiasFp16WorkspaceSize(blockAxisMismatchStorage), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantBatchMatmulWeightNzStorageShape, HalfC0StorageRejectedForMxA8W4OnDav3510)
{
    constexpr int64_t kOuterKBlocks = (kMxA8W4K + kMxA8W4NzC0 - 1) / kMxA8W4NzC0;
    constexpr int64_t kOuterNBlocks = (kMxA8W4N + kMxA8W4NzBlockRows - 1) / kMxA8W4NzBlockRows;
    constexpr int64_t kC0PackingRatio = 2;
    const std::vector<int64_t> legalStorage = {kOuterKBlocks, kOuterNBlocks, kMxA8W4NzBlockRows, kMxA8W4NzC0};
    // Doubling the outer K blocks and halving C0 preserves the element count.
    // This would fit the packing rule without its required derived C0 of 64.
    const std::vector<int64_t> halvedC0Storage = {kOuterKBlocks * kC0PackingRatio, kOuterNBlocks, kMxA8W4NzBlockRows,
                                                  kMxA8W4NzC0 / kC0PackingRatio};

    ASSERT_EQ(QueryDav3510MxA8W4BiasFp16WorkspaceSize(legalStorage), ACLNN_SUCCESS);
    EXPECT_EQ(QueryDav3510MxA8W4BiasFp16WorkspaceSize(halvedC0Storage), ACLNN_ERR_PARAM_INVALID);
}
