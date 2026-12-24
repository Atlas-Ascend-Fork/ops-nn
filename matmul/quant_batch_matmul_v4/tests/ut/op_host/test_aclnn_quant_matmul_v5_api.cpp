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
#include <fstream>
#include <gmock/gmock.h>
#include <algorithm>
#include <vector>
#include <array>
#include <map>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_quant_matmul_v5.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace ut_str;

using namespace std;
using namespace op;

struct QuantBatchMatmulV5TestParam {
    string caseName;
    NpuArch arch = NpuArch::DAV_2201;
    vector<int64_t> x1Shape;
    vector<int64_t> x2Shape;
    vector<int64_t> x1StorageShape;
    vector<int64_t> x2StorageShape;
    vector<int64_t> scaleShape;
    vector<int64_t> offsetShape;
    vector<int64_t> pertokenScaleShape;
    vector<int64_t> biasShape;
    vector<int64_t> yScaleShape;
    vector<int64_t> x1OffsetShape;
    vector<int64_t> yOffsetShape;
    vector<int64_t> outShape;
    vector<int64_t> outStride;
    vector<int64_t> outStorageShape;
    int64_t outOffset = 0;
    vector<int64_t> x1_stride;
    vector<int64_t> x2_stride;
    aclDataType x1Type;
    aclDataType x2Type;
    aclDataType scaleType;
    aclDataType offsetType;
    aclDataType pertokenType;
    aclDataType biasType;
    aclDataType yScaleType;
    aclDataType x1OffsetType;
    aclDataType yOffsetType;
    aclDataType outType;
    bool transposeX1;
    bool transposeX2;
    int64_t groupSize;
    aclnnStatus expect_ret;
    bool check_ret = true;
    aclFormat x1Format = aclFormat::ACL_FORMAT_ND;
    aclFormat x2Format = aclFormat::ACL_FORMAT_ND;
};

class l2_QuantBatchMatmulV5_test_dav3510 : public testing::TestWithParam<QuantBatchMatmulV5TestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV5_test_dav3510 SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV5_test_dav3510 TearDown" << endl; }
};

class l2_QuantBatchMatmulV5_test_910B2 : public testing::TestWithParam<QuantBatchMatmulV5TestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV5_test_910B2 SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV5_test_910B2 TearDown" << endl; }
};

class l2_QuantBatchMatmulV5_test_arch92 : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV5_test_arch92 SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV5_test_arch92 TearDown" << endl; }
};

vector<int64_t> GenerateNZShape(const vector<int64_t>& viewShape, const aclDataType& dtype)
{
    if (viewShape.size() < 2) {
        throw invalid_argument("size of viewShape must >= 2 when create fractalNz shape, actual is " +
                               std::to_string(viewShape.size()));
    }
    if (dtype != ACL_FLOAT8_E4M3FN) {
        throw invalid_argument("only support dtype float8_e4m3fn when create fractalNz shape, actual is " +
                               std::to_string(static_cast<int32_t>(dtype)));
    }
    int64_t c0 = 32;
    vector<int64_t> storageShape(viewShape.size() + 2, 0);
    copy(viewShape.begin(), viewShape.end() - 2, storageShape.begin());
    int64_t x = viewShape[viewShape.size() - 2];
    int64_t y = viewShape[viewShape.size() - 1];
    storageShape[storageShape.size() - 4] = ceil(static_cast<double>(y) / c0);
    storageShape[storageShape.size() - 3] = ceil(static_cast<double>(x) / 16);
    storageShape[storageShape.size() - 2] = 16;
    storageShape[storageShape.size() - 1] = c0;
    return storageShape;
}

static std::string GetRepoRootPath() { return ut_str::GetExeDirPath() + "../../../../"; }

static std::vector<QuantBatchMatmulV5TestParam> LoadParamsFromCsv(const string& socVersion, NpuArch arch)
{
    std::vector<QuantBatchMatmulV5TestParam> params;
    const std::string rootPath = GetRepoRootPath();
    const std::string casePath(rootPath +
                               "matmul/quant_batch_matmul_v4/tests/ut/op_host/test_aclnn_quant_matmul_v5_api.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        std::cout << "Failed to open the test case file " << casePath << std::endl;
        return params;
    }

    std::string line;
    std::vector<std::string> headers;
    while (std::getline(csvData, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> cols;
        SplitStr2Vec(line, ",", cols);
        if (headers.empty()) {
            for (const auto& col : cols) {
                headers.push_back(Trim(col));
            }
            continue;
        }
        std::map<std::string, std::string> row;
        for (size_t i = 0; i < headers.size(); ++i) {
            row[headers[i]] = i < cols.size() ? Trim(cols[i]) : "";
        }
        if (row["socVersion"] != socVersion) {
            continue;
        }
        QuantBatchMatmulV5TestParam param;
        param.caseName = row["caseName"];
        param.arch = arch;
        param.x1Shape = ParseInt64Vec(row["x1Shape"]);
        param.x2Shape = ParseInt64Vec(row["x2Shape"]);
        if (row.find("x1StorageShape") != row.end()) {
            param.x1StorageShape = ParseInt64Vec(row["x1StorageShape"]);
        }
        if (row.find("x2StorageShape") != row.end()) {
            param.x2StorageShape = ParseInt64Vec(row["x2StorageShape"]);
        }
        param.scaleShape = ParseInt64Vec(row["scaleShape"]);
        param.offsetShape = ParseInt64Vec(row["offsetShape"]);
        param.pertokenScaleShape = ParseInt64Vec(row["pertokenScaleShape"]);
        param.biasShape = ParseInt64Vec(row["biasShape"]);
        param.yScaleShape = ParseInt64Vec(row["yScaleShape"]);
        param.x1OffsetShape = ParseInt64Vec(row["x1OffsetShape"]);
        param.yOffsetShape = ParseInt64Vec(row["yOffsetShape"]);
        param.outShape = ParseInt64Vec(row["outShape"]);
        param.outStride = ParseInt64Vec(row["outStride"]);
        param.outStorageShape = ParseInt64Vec(row["outStorageShape"]);
        param.outOffset = row["outOffset"].empty() ? 0 : stoll(row["outOffset"]);
        param.x1_stride = ParseInt64Vec(row["x1Stride"]);
        param.x2_stride = ParseInt64Vec(row["x2Stride"]);
        param.x1Type = ParseAclDataType(row["x1Type"], ACL_FLOAT);
        param.x2Type = ParseAclDataType(row["x2Type"], ACL_FLOAT);
        param.scaleType = ParseAclDataType(row["scaleType"], ACL_FLOAT);
        param.offsetType = ParseAclDataType(row["offsetType"], ACL_FLOAT);
        param.pertokenType = ParseAclDataType(row["pertokenType"], ACL_FLOAT);
        param.biasType = ParseAclDataType(row["biasType"], ACL_FLOAT);
        param.yScaleType = ParseAclDataType(row["yScaleType"], ACL_FLOAT);
        param.x1OffsetType = ParseAclDataType(row["x1OffsetType"], ACL_FLOAT);
        param.yOffsetType = ParseAclDataType(row["yOffsetType"], ACL_FLOAT);
        param.outType = ParseAclDataType(row["outType"], ACL_FLOAT);
        param.transposeX1 = ParseBool(row["transposeX1"]);
        param.transposeX2 = ParseBool(row["transposeX2"]);
        param.groupSize = row["groupSize"].empty() ? 0 : stoll(row["groupSize"]);
        param.expect_ret = ParseAclnnStatus(row["expectRet"]);
        if (row.find("checkRet") != row.end() && !row["checkRet"].empty()) {
            param.check_ret = ParseBool(row["checkRet"]);
        }
        if (row.find("x1Format") != row.end() && !row["x1Format"].empty()) {
            param.x1Format = ParseAclFormat(row["x1Format"]);
        }
        param.x2Format = ParseAclFormat(row["x2Format"]);
        params.push_back(param);
    }
    return params;
}

static void TestOneParamCase(const QuantBatchMatmulV5TestParam& param)
{
    std::cout << "run case " << param.caseName << std::endl;
    op::NpuArchManager archManager(param.arch);
    vector<int64_t> stride;
    void* deviceAddr = nullptr;
    aclTensor* x1Desc = nullptr;
    if (param.x1Shape.size() > 0) {
        const vector<int64_t> x1Stride = param.x1_stride.empty() ? MakeDefaultStride(param.x1Shape) : param.x1_stride;
        const vector<int64_t> x1StorageShape = param.x1StorageShape.empty() ? param.x1Shape : param.x1StorageShape;
        x1Desc = aclCreateTensor(param.x1Shape.data(), param.x1Shape.size(), param.x1Type, x1Stride.data(), 0,
                                 param.x1Format, x1StorageShape.data(), x1StorageShape.size(), deviceAddr);
    }
    aclTensor* x2Desc = nullptr;
    if (param.x2Shape.size() > 0) {
        const aclFormat format = param.x2Format;
        vector<int64_t> storageShape = param.x2StorageShape;
        if (storageShape.empty()) {
            if ((format == aclFormat::ACL_FORMAT_FRACTAL_NZ_C0_32 || format == aclFormat::ACL_FORMAT_FRACTAL_NZ) &&
                param.x2Type == ACL_FLOAT8_E4M3FN) {
                storageShape = GenerateNZShape(param.x2Shape, param.x2Type);
            } else {
                storageShape = param.x2Shape;
            }
        }

        const vector<int64_t> x2Stride = param.x2_stride.empty() ? MakeDefaultStride(param.x2Shape) : param.x2_stride;
        x2Desc = aclCreateTensor(param.x2Shape.data(), param.x2Shape.size(), param.x2Type, x2Stride.data(), 0, format,
                                 storageShape.data(), storageShape.size(), deviceAddr);
    }
    aclTensor* scaleDesc = nullptr;
    if (param.scaleShape.size() > 0) {
        scaleDesc = aclCreateTensor(param.scaleShape.data(), param.scaleShape.size(), param.scaleType, stride.data(), 0,
                                    aclFormat::ACL_FORMAT_ND, param.scaleShape.data(), param.scaleShape.size(),
                                    deviceAddr);
    }
    aclTensor* offsetDesc = nullptr;
    if (param.offsetShape.size() > 0) {
        offsetDesc = aclCreateTensor(param.offsetShape.data(), param.offsetShape.size(), param.offsetType,
                                     stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.offsetShape.data(),
                                     param.offsetShape.size(), deviceAddr);
    }
    aclTensor* pertokenDesc = nullptr;
    if (param.pertokenScaleShape.size() > 0) {
        pertokenDesc = aclCreateTensor(param.pertokenScaleShape.data(), param.pertokenScaleShape.size(),
                                       param.pertokenType, stride.data(), 0, aclFormat::ACL_FORMAT_ND,
                                       param.pertokenScaleShape.data(), param.pertokenScaleShape.size(), deviceAddr);
    }
    aclTensor* biasDesc = nullptr;
    if (param.biasShape.size() > 0) {
        biasDesc = aclCreateTensor(param.biasShape.data(), param.biasShape.size(), param.biasType, stride.data(), 0,
                                   aclFormat::ACL_FORMAT_ND, param.biasShape.data(), param.biasShape.size(),
                                   deviceAddr);
    }
    aclTensor* outDesc = nullptr;
    if (param.outShape.size() > 0) {
        ASSERT_TRUE(param.outStride.empty() || param.outStride.size() == param.outShape.size());
        const auto& storage = param.outStorageShape.empty() ? param.outShape : param.outStorageShape;
        outDesc = aclCreateTensor(param.outShape.data(), param.outShape.size(), param.outType, param.outStride.data(),
                                  param.outOffset, aclFormat::ACL_FORMAT_ND, storage.data(), storage.size(),
                                  deviceAddr);
    }
    aclTensor* yScaleDesc = nullptr;
    if (param.yScaleShape.size() > 0) {
        yScaleDesc = aclCreateTensor(param.yScaleShape.data(), param.yScaleShape.size(), param.yScaleType,
                                     stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.yScaleShape.data(),
                                     param.yScaleShape.size(), deviceAddr);
    }
    aclTensor* x1OffsetDesc = nullptr;
    if (param.x1OffsetShape.size() > 0) {
        x1OffsetDesc = aclCreateTensor(param.x1OffsetShape.data(), param.x1OffsetShape.size(), param.x1OffsetType,
                                       stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.x1OffsetShape.data(),
                                       param.x1OffsetShape.size(), deviceAddr);
    }
    aclTensor* yOffsetDesc = nullptr;
    if (param.yOffsetShape.size() > 0) {
        yOffsetDesc = aclCreateTensor(param.yOffsetShape.data(), param.yOffsetShape.size(), param.yOffsetType,
                                      stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.yOffsetShape.data(),
                                      param.yOffsetShape.size(), deviceAddr);
    }

    aclnnStatus aclRet;
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1Desc, x2Desc, pertokenDesc, scaleDesc, yScaleDesc, x1OffsetDesc, offsetDesc,
                              yOffsetDesc, biasDesc, param.transposeX1, param.transposeX2, param.groupSize),
                        OUTPUT(outDesc));
    uint64_t workspace_size = 0;
    aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    if (param.check_ret) {
        ASSERT_EQ(aclRet, param.expect_ret);
    } else {
        std::cout << "skip ret check for case " << param.caseName << ", actual ret " << aclRet << std::endl;
    }
    std::cout << "end case " << param.caseName << std::endl;
}

TEST_P(l2_QuantBatchMatmulV5_test_dav3510, dav3510_generalTest)
{
    QuantBatchMatmulV5TestParam param = GetParam();
    TestOneParamCase(param);
}

TEST_P(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_generalTest)
{
    QuantBatchMatmulV5TestParam param = GetParam();
    TestOneParamCase(param);
}

static const std::vector<QuantBatchMatmulV5TestParam> kCasesParamsDav3510 = LoadParamsFromCsv("Dav3510",
                                                                                              Ops::Base::DAV_3510);
static const std::vector<QuantBatchMatmulV5TestParam> kCasesParams910B2 = LoadParamsFromCsv("Ascend910B2",
                                                                                            NpuArch::DAV_2201);

INSTANTIATE_TEST_SUITE_P(Dav3510_QuantBatchMatmulV5, l2_QuantBatchMatmulV5_test_dav3510,
                         testing::ValuesIn(kCasesParamsDav3510));
INSTANTIATE_TEST_SUITE_P(Ascend910B2_QuantBatchMatmulV5, l2_QuantBatchMatmulV5_test_910B2,
                         testing::ValuesIn(kCasesParams910B2));

using QuantBatchMatmulV5Arch92 = testing::TestWithParam<QuantBatchMatmulV5TestParam>;

TEST_P(QuantBatchMatmulV5Arch92, GeneralTest) { TestOneParamCase(GetParam()); }

INSTANTIATE_TEST_SUITE_P(Dav9201, QuantBatchMatmulV5Arch92,
                         testing::ValuesIn(LoadParamsFromCsv("Dav92", Ops::Base::DAV_9201)));
INSTANTIATE_TEST_SUITE_P(Dav9202, QuantBatchMatmulV5Arch92,
                         testing::ValuesIn(LoadParamsFromCsv("Dav92", Ops::Base::DAV_9202)));

static void ThreadFunc(const QuantBatchMatmulV5TestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const QuantBatchMatmulV5TestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_multi_thread)
{
    TestMultiThread(kCasesParams910B2.data(), kCasesParams910B2.size(), 3);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_k_mismatch_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({33, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_x1_min_dim_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend310P_A8W8_pertoken_transdata)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend310P_A8W8_pertoken)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 2, 16, 32});
    TensorDesc pertoken_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend310P_A8W8_pertoken_offset_error)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              offset_desc, (aclTensor*)nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend310P_A8W8_pertoken_output_dtype_error)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend310P_A8W8_perchannel)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend310P_A4W4_error)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT4, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, npu_arch_error)
{
    SocVersionManager versionManager(SocVersion::ASCEND910);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_RUNTIME_ERROR);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_mx_scale_transpose_contiguous)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({128, 128}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    TensorDesc x1scale_desc = TensorDesc({16, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 32, 1});
    TensorDesc x2scale_desc = TensorDesc({128, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 256, 1});
    TensorDesc bias_desc = TensorDesc({1, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, true, 32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_A8W4F_TCG_fp16_ok)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({16, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc yscale_desc = TensorDesc({1, 16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x2scale_desc, yscale_desc, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, true, 32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_A8W8_special_output_reshape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({1, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 1}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({1}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 1}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

namespace {
// The API packs M, N and K in consecutive 16-bit fields, with K in the low bits.
constexpr int64_t MX_GROUP_SIZE = 0x0001'0001'0020;          // (1, 1, 32)
constexpr int64_t GROUP_BLOCK_GROUP_SIZE = 0x0001'0080'0080; // (1, 128, 128)
constexpr int64_t BLOCK_BLOCK_GROUP_SIZE = 0x0080'0080'0080; // (128, 128, 128)

static TensorDesc Int8Matrix(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides = {},
                             const std::vector<int64_t>& storage = {}, int64_t offset = 0)
{
    return TensorDesc(shape, ACL_INT8, ACL_FORMAT_ND, strides, offset, storage);
}

static aclnnStatus QueryBroadcastWorkspace(const TensorDesc& x1, const TensorDesc& x2, const TensorDesc* x1Scale,
                                           const TensorDesc& x2Scale, const TensorDesc& out, int64_t groupSize,
                                           uint64_t& workspace)
{
    auto a = x1.ToAclType();
    auto b = x2.ToAclType();
    auto scaleB = x2Scale.ToAclType();
    auto scaleA = x1Scale ? x1Scale->ToAclType() : decltype(scaleB)(nullptr, scaleB.get_deleter());
    auto y = out.ToAclType();
    const auto shape = b->GetViewShape();
    const auto storage = b->GetStorageShape();
    const auto strides = b->GetViewStrides();
    const auto offset = b->GetViewOffset();
    aclOpExecutor* executor = nullptr;
    auto status = aclnnQuantMatmulV5GetWorkspaceSize(a.get(), b.get(), scaleA.get(), scaleB.get(), nullptr, nullptr,
                                                     nullptr, nullptr, nullptr, false, false, groupSize, y.get(),
                                                     &workspace, &executor);
    delete executor;
    EXPECT_EQ(b->GetViewShape(), shape);
    EXPECT_EQ(b->GetStorageShape(), storage);
    EXPECT_EQ(b->GetViewStrides(), strides);
    EXPECT_EQ(b->GetViewOffset(), offset);
    return status;
}
} // namespace

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_int8_batches_match_singleton_workspace)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t WEIGHT_SLICE_ELEMENTS = 32 * 64; // K * N for one INT8 weight matrix.
    constexpr int64_t WEIGHT_VIEW_OFFSET = 7;          // Skip a nonzero prefix in the underlying storage.
    const TensorDesc scale({64}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto activation = Int8Matrix({4, 16, 32});
    const auto weight = Int8Matrix({4, 32, 64});
    const TensorDesc out({4, 16, 64}, ACL_INT32, ACL_FORMAT_ND);
    struct Case {
        const char* name;
        TensorDesc x1, x2, singletonX1, singletonX2, out;
    };
    const Case cases[] = {
        {"transposed weight with offset", activation,
         Int8Matrix({4, 32, 64}, {0, 1, 32}, {WEIGHT_VIEW_OFFSET + WEIGHT_SLICE_ELEMENTS}, WEIGHT_VIEW_OFFSET),
         activation,
         Int8Matrix({1, 32, 64}, {0, 1, 32}, {WEIGHT_VIEW_OFFSET + WEIGHT_SLICE_ELEMENTS}, WEIGHT_VIEW_OFFSET), out},
        {"activation", Int8Matrix({4, 16, 32}, {0, 32, 1}, {1, 16, 32}), weight, Int8Matrix({1, 16, 32}), weight, out},
        {"unequal ranks", Int8Matrix({2, 4, 16, 32}), Int8Matrix({4, 32, 64}, {0, 64, 1}, {1, 32, 64}),
         Int8Matrix({2, 4, 16, 32}), Int8Matrix({1, 32, 64}), TensorDesc({2, 4, 16, 64}, ACL_INT32, ACL_FORMAT_ND)},
        {"one shared axis", Int8Matrix({2, 4, 16, 32}),
         Int8Matrix({2, 4, 32, 64}, {0, WEIGHT_SLICE_ELEMENTS, 64, 1}, {1, 4, 32, 64}), Int8Matrix({2, 4, 16, 32}),
         Int8Matrix({1, 4, 32, 64}), TensorDesc({2, 4, 16, 64}, ACL_INT32, ACL_FORMAT_ND)},
        {"four shared axes", Int8Matrix({2, 3, 4, 5, 16, 32}),
         Int8Matrix({2, 3, 4, 5, 32, 64}, {0, 0, 0, 0, 64, 1}, {1, 1, 1, 1, 32, 64}), Int8Matrix({2, 3, 4, 5, 16, 32}),
         Int8Matrix({1, 1, 1, 1, 32, 64}), TensorDesc({2, 3, 4, 5, 16, 64}, ACL_INT32, ACL_FORMAT_ND)}};
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        uint64_t expanded = 0;
        uint64_t singleton = 0;
        ASSERT_EQ(QueryBroadcastWorkspace(c.x1, c.x2, nullptr, scale, c.out, 0, expanded), ACLNN_SUCCESS);
        ASSERT_EQ(QueryBroadcastWorkspace(c.singletonX1, c.singletonX2, nullptr, scale, c.out, 0, singleton),
                  ACLNN_SUCCESS);
        EXPECT_EQ(expanded, singleton);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_int8_batches_preserve_output_and_validation)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const TensorDesc scale({64}, ACL_FLOAT, ACL_FORMAT_ND);
    const TensorDesc out({4, 16, 64}, ACL_INT32, ACL_FORMAT_ND);
    const auto activation = Int8Matrix({4, 16, 32});
    const auto sharedWeight = Int8Matrix({4, 32, 64}, {0, 64, 1}, {1, 32, 64});
    const TensorDesc nzWeight({4, 32, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {0, 64, 1}, 0, {1, 2, 2, 16, 32});
    struct Case {
        const char* name;
        TensorDesc x1, x2, out;
        aclnnStatus expected;
    };
    const Case cases[] = {
        {"both expanded", Int8Matrix({4, 16, 32}, {0, 32, 1}, {1, 16, 32}), sharedWeight, out, ACLNN_SUCCESS},
        {"other singleton", Int8Matrix({1, 16, 32}), sharedWeight, out, ACLNN_SUCCESS},
        {"other without batch", Int8Matrix({16, 32}), sharedWeight, out, ACLNN_SUCCESS},
        {"matrix axis expanded", activation, Int8Matrix({4, 32, 64}, {64, 0, 1}, {4, 1, 64}), out, ACLNN_SUCCESS},
        {"invalid input batch", activation, Int8Matrix({3, 32, 64}, {0, 64, 1}, {1, 32, 64}), out,
         ACLNN_ERR_PARAM_INVALID},
        {"invalid output batch", activation, sharedWeight, TensorDesc({1, 16, 64}, ACL_INT32, ACL_FORMAT_ND),
         ACLNN_ERR_PARAM_INVALID},
        {"NZ weight", activation, nzWeight, out, ACLNN_ERR_PARAM_INVALID},
        {"expanded activation with NZ weight", Int8Matrix({4, 16, 32}, {0, 32, 1}, {1, 16, 32}), nzWeight, out,
         ACLNN_ERR_PARAM_INVALID}};
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        uint64_t workspace = 0;
        EXPECT_EQ(QueryBroadcastWorkspace(c.x1, c.x2, nullptr, scale, c.out, 0, workspace), c.expected);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_grouped_matrix_and_scale_match_singleton_workspace)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const TensorDesc x1({4, 128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc expandedX2({4, 256, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {0, 256, 1}, 0, {1, 256, 256});
    const TensorDesc singletonX2({1, 256, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc out({4, 128, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    struct Case {
        const char* name;
        int64_t groupSize;
        TensorDesc x1Scale, expandedScale, singletonScale, varyingScale;
    };
    // K=256 gives eight MX groups of 32, stored as four pairs. G-B and B-B group K and N by 128.
    const Case cases[] = {
        {"MX", MX_GROUP_SIZE, TensorDesc({4, 128, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND),
         TensorDesc({4, 4, 256, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {0, 256 * 2, 2, 1}, 0, {1, 4, 256, 2}),
         TensorDesc({1, 4, 256, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND),
         TensorDesc({4, 4, 256, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND)},
        {"G-B", GROUP_BLOCK_GROUP_SIZE, TensorDesc({4, 128, 2}, ACL_FLOAT, ACL_FORMAT_ND),
         TensorDesc({4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {0, 2, 1}, 0, {1, 2, 2}),
         TensorDesc({1, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND)},
        {"B-B", BLOCK_BLOCK_GROUP_SIZE, TensorDesc({4, 1, 2}, ACL_FLOAT, ACL_FORMAT_ND),
         TensorDesc({4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {0, 2, 1}, 0, {1, 2, 2}),
         TensorDesc({1, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND)}};
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        auto query = [&x1, &c, &out](const TensorDesc& weight, const TensorDesc& scale, uint64_t& ws) {
            return QueryBroadcastWorkspace(x1, weight, &c.x1Scale, scale, out, c.groupSize, ws);
        };
        uint64_t expanded = 0;
        uint64_t singleton = 0;
        uint64_t varying = 0;
        ASSERT_EQ(query(expandedX2, c.expandedScale, expanded), ACLNN_SUCCESS);
        ASSERT_EQ(query(singletonX2, c.singletonScale, singleton), ACLNN_SUCCESS);
        EXPECT_EQ(expanded, singleton);
        EXPECT_EQ(query(expandedX2, c.varyingScale, varying), ACLNN_SUCCESS);
        EXPECT_EQ(query(singletonX2, c.varyingScale, varying), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(query(expandedX2, c.singletonScale, varying), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, transposed_mx_matrix_accepts_strided_scale_pairs)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const TensorDesc x1({32, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc x2({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc transposedX1({32, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {1, 32}, 0, {128, 32});
    const TensorDesc transposedX2({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc x1Scale({32, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc x2Scale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc out({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);

    // Match the MX view ST cases. Both scale views start five elements into their storage.
    constexpr int64_t SCALE_OFFSET = 5;
    struct Case {
        const char* name;
        vector<int64_t> stridesA, stridesB;
        int64_t storageA, storageB;
    };
    const Case cases[] = {
        {"broadcast", {2, 64, 0}, {2, 4, 0}, 133, 261},
        {"separate planes", {1, 32, 64}, {1, 2, 128}, 133, 261},
        {"strided slice", {2, 64, 128}, {2, 4, 256}, 261, 517},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const TensorDesc scaleA({32, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, c.stridesA, SCALE_OFFSET, {c.storageA});
        const TensorDesc scaleB({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, c.stridesB, SCALE_OFFSET, {c.storageB});
        uint64_t workspace = 0;
        EXPECT_EQ(QueryBroadcastWorkspace(transposedX1, x2, &scaleA, x2Scale, out, MX_GROUP_SIZE, workspace),
                  ACLNN_SUCCESS);
        EXPECT_EQ(QueryBroadcastWorkspace(x1, transposedX2, &x1Scale, scaleB, out, MX_GROUP_SIZE, workspace),
                  ACLNN_SUCCESS);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_mx_only_folds_axes_shared_by_matrix_and_scale)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const TensorDesc x1({2, 4, 32, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc x1Scale({2, 4, 32, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc x2({2, 4, 256, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {0, 0, 128, 1}, 0, {1, 1, 256, 128});
    constexpr int64_t SCALE_BATCH_STRIDE = 4 * 128 * 2; // Four K-group pairs per output column.
    const TensorDesc x2Scale({2, 4, 4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {0, SCALE_BATCH_STRIDE, 256, 2, 1}, 0,
                             {1, 4, 4, 128, 2});
    const TensorDesc singletonX2({1, 4, 256, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {0, 0, 128, 1}, 0,
                                 {1, 1, 256, 128});
    const TensorDesc singletonScale({1, 4, 4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND,
                                    {0, SCALE_BATCH_STRIDE, 256, 2, 1});
    const TensorDesc out({2, 4, 32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t expanded = 0;
    uint64_t singleton = 0;
    ASSERT_EQ(QueryBroadcastWorkspace(x1, x2, &x1Scale, x2Scale, out, MX_GROUP_SIZE, expanded), ACLNN_SUCCESS);
    ASSERT_EQ(QueryBroadcastWorkspace(x1, singletonX2, &x1Scale, singletonScale, out, MX_GROUP_SIZE, singleton),
              ACLNN_SUCCESS);
    EXPECT_EQ(expanded, singleton);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_transposed_mx_matches_zero_stride_singleton)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const TensorDesc x1Scale({4, 32, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    for (auto dtype : {ACL_FLOAT8_E4M3FN, ACL_FLOAT4_E2M1}) {
        SCOPED_TRACE(dtype);
        const TensorDesc x1({4, 32, 256}, dtype, ACL_FORMAT_ND);
        const TensorDesc out({4, 32, 128}, dtype == ACL_FLOAT4_E2M1 ? ACL_FLOAT16 : ACL_FLOAT, ACL_FORMAT_ND);
        auto query = [dtype, &x1, &x1Scale, &out](int64_t batch, uint64_t& workspace) {
            const TensorDesc x2({batch, 256, 128}, dtype, ACL_FORMAT_ND, {0, 1, 256}, 0, {1, 128, 256});
            // Swap N and the four K-group pairs in [N, 4, 2], preserving the innermost pair.
            const TensorDesc x2Scale({batch, 4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {0, 2, 8, 1}, 0,
                                     {1, 128, 4, 2});
            return QueryBroadcastWorkspace(x1, x2, &x1Scale, x2Scale, out, MX_GROUP_SIZE, workspace);
        };
        uint64_t expanded = 0;
        uint64_t singleton = 0;
        ASSERT_EQ(query(4, expanded), ACLNN_SUCCESS);
        ASSERT_EQ(query(1, singleton), ACLNN_SUCCESS);
        EXPECT_EQ(expanded, singleton);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_fp4_weight_preserves_inner_axis_validation)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const TensorDesc x1({4, 32, 256}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    // N=127 deliberately violates the even inner-axis requirement for packed FP4 values.
    const TensorDesc x2({4, 256, 127}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {0, 1, 256}, 0, {1, 127, 256});
    const TensorDesc x1Scale({4, 32, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc x2Scale({4, 4, 127, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {0, 2, 8, 1}, 0, {1, 127, 4, 2});
    const TensorDesc out({4, 32, 127}, ACL_FLOAT16, ACL_FORMAT_ND);
    uint64_t workspace = 0;
    EXPECT_EQ(QueryBroadcastWorkspace(x1, x2, &x1Scale, x2Scale, out, MX_GROUP_SIZE, workspace),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, expanded_mx_weight_keeps_original_scale_validation)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (auto dtype : {ACL_FLOAT8_E4M3FN, ACL_FLOAT4_E2M1}) {
        TensorDesc x1({4, 32, 256}, dtype, ACL_FORMAT_ND);
        TensorDesc x2({4, 256, 128}, dtype, ACL_FORMAT_ND, {0, 1, 256}, 0, {1, 128, 256});
        TensorDesc x1Scale({4, 32, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        TensorDesc out({4, 32, 128}, dtype == ACL_FLOAT4_E2M1 ? ACL_FLOAT16 : ACL_FLOAT, ACL_FORMAT_ND);
        const TensorDesc batchVarying({4, 4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {4 * 128 * 2, 2, 8, 1});
        const TensorDesc wrongAxes({4, 128, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {0, 8, 2, 1}, 0, {1, 128, 4, 2});
        const TensorDesc invalidRank({4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {0, 2, 1}, 0, {1, 128, 2});
        const TensorDesc scaleNz({4, 4, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, {0, 256, 2, 1}, 0,
                                 {1, 8, 4, 16, 2});
        for (const auto& x2Scale : {batchVarying, wrongAxes, invalidRank, scaleNz}) {
            uint64_t workspace = 0;
            EXPECT_EQ(QueryBroadcastWorkspace(x1, x2, &x1Scale, x2Scale, out, MX_GROUP_SIZE, workspace),
                      ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_get_transpose_attr_special_case)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 16}, ACL_INT8, ACL_FORMAT_ND, {1, 16});
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({1}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_dav3510, dav3510_get_transpose_attr_swap_case)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND, {1, 16});
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({1}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 16}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, false, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_A8W4Int_NZ_TCG_transposeX2_true_err)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 2, 16, 16});
    TensorDesc x2scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x2scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, true, 0),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_A8W4Int_NZ_MX_transposeX2_false_err)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 2, 16, 16});
    TensorDesc x1scale_desc = TensorDesc({16, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({16, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, false, 32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_arch92, arch92_scale_nz_rejected)
{
    for (const auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        op::NpuArchManager archManager(arch);
        const aclFormat scaleFormat = arch == Ops::Base::DAV_9201 ? ACL_FORMAT_FRACTAL_NZ : ACL_FORMAT_FRACTAL_NZ_C0_2;
        TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2scale_desc = TensorDesc({16}, ACL_UINT64, scaleFormat);
        TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(
            aclnnQuantMatmulV5,
            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x2scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                  (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, false, 0),
            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_arch92, arch92_weight_nz_rejected)
{
    for (const auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        op::NpuArchManager archManager(arch);
        TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 2, 16, 32});
        TensorDesc x2scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(
            aclnnQuantMatmulV5,
            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x2scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                  (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, false, 0),
            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_QuantBatchMatmulV5_test_arch92, arch92_nd_success)
{
    for (const auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        op::NpuArchManager archManager(arch);
        TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x2scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(
            aclnnQuantMatmulV5,
            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x2scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                  (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, false, 0),
            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    }
}

// G-B(A8W8 perblock) 在 A3(ASCEND910_93) 门控下 bias 缺省应首段返回 161002（issue 11733 变体 A）
TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910_93_perblock_bias_null_err)
{
    SocVersionManager versionManager(SocVersion::ASCEND910_93);
    TensorDesc x1_desc = TensorDesc({16, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({256, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({16, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, true, GROUP_BLOCK_GROUP_SIZE),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// G-B(A8W8 perblock) 在 A3(ASCEND910_93) 门控下 n/k 对齐且 bias=FLOAT32 时不应被新增校验拒绝
TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910_93_perblock_aligned_bias_fp32_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910_93);
    TensorDesc x1_desc = TensorDesc({16, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({256, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({16, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, bias_desc, false, true, GROUP_BLOCK_GROUP_SIZE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// G-B(A8W8 perblock) 在 KIRINX90 门控下 bias 缺省应首段返回 161002（issue 11733 变体 A）
TEST_F(l2_QuantBatchMatmulV5_test_910B2, kirinx90_perblock_bias_null_err)
{
    SocVersionManager versionManager(SocVersion::KIRINX90);
    TensorDesc x1_desc = TensorDesc({16, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({256, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({16, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, false, true, GROUP_BLOCK_GROUP_SIZE),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

namespace {
class QuantV5ArchTest : public testing::TestWithParam<NpuArch> {
protected:
    NpuArchManager arch{GetParam()};
    uint64_t workspace = 0;
};

TEST_P(QuantV5ArchTest, EmptyOutputAxes)
{
    for (bool zeroM : {true, false}) {
        SCOPED_TRACE(zeroM);
        int64_t m = zeroM ? 0 : 16;
        int64_t n = zeroM ? 16 : 0;
        TensorDesc scale({1}, ACL_UINT64, ACL_FORMAT_ND);
        TensorDesc out({m, n}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto status = QueryBroadcastWorkspace(Int8Matrix({m, 32}), Int8Matrix({32, n}), nullptr, scale, out, 0,
                                              workspace);
        if (GetParam() == Ops::Base::DAV_3510) {
            EXPECT_EQ(status, ACLNN_SUCCESS);
            EXPECT_EQ(workspace, 0U);
        } else {
            // The 960 path validates both operands in QuantMatmulChecker::CheckEmptyTensor.
            EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_P(QuantV5ArchTest, RejectsOutOfBoundsWeightView)
{
    TensorDesc scale({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto x = Int8Matrix({16, 32});
    auto w = Int8Matrix({32, 16}, {16, 1}, {32, 16}, 1);
    EXPECT_EQ(QueryBroadcastWorkspace(x, w, nullptr, scale, out, 0, workspace), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(QuantV5ArchTest, RejectsMissingScaleAndMismatchedReduction)
{
    auto x = Int8Matrix({16, 32});
    auto w = Int8Matrix({64, 16});
    TensorDesc out({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc scale({16}, ACL_UINT64, ACL_FORMAT_ND);
    EXPECT_EQ(QueryBroadcastWorkspace(x, w, nullptr, scale, out, 0, workspace), ACLNN_ERR_PARAM_INVALID);
    auto a = x.ToAclType();
    auto b = Int8Matrix({32, 16}).ToAclType();
    auto y = out.ToAclType();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnQuantMatmulV5GetWorkspaceSize(a.get(), b.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, false, false, 0, y.get(), &workspace, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    delete executor;
}

TEST_P(QuantV5ArchTest, Fp8Fp4MicroScaling)
{
    auto x = TensorDesc({16, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto weight = TensorDesc({32, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
    auto xScale = TensorDesc({16, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto out = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    for (int64_t pairSize : {2, 1}) {
        SCOPED_TRACE(pairSize);
        auto wScale = TensorDesc({32, 1, pairSize}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
        aclOpExecutor* executor = nullptr;
        auto status = aclnnQuantMatmulV5GetWorkspaceSize(x.get(), weight.get(), xScale.get(), wScale.get(), nullptr,
                                                         nullptr, nullptr, nullptr, nullptr, false, true, 32, out.get(),
                                                         &workspace, &executor);
        bool valid = GetParam() == Ops::Base::DAV_3510 && pairSize == 2;
        EXPECT_EQ(status, valid ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
        delete executor;
    }
}

TEST_P(QuantV5ArchTest, RejectsOutputScaleAndUnsupportedOffsetsForInt8)
{
    auto x = Int8Matrix({16, 32}).ToAclType();
    auto w = Int8Matrix({32, 16}).ToAclType();
    auto scale = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND).ToAclType();
    auto optional = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto y = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    for (size_t index : {0U, 1U, 3U}) {
        SCOPED_TRACE(index);
        std::array<const aclTensor*, 4> args{};
        args[index] = optional.get();
        aclOpExecutor* executor = nullptr;
        auto status = aclnnQuantMatmulV5GetWorkspaceSize(x.get(), w.get(), nullptr, scale.get(), args[0], args[1],
                                                         args[2], args[3], nullptr, false, false, 0, y.get(),
                                                         &workspace, &executor);
        EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
        delete executor;
    }
}

TEST_P(QuantV5ArchTest, RejectsVectorsInMatrixSlots)
{
    auto x = Int8Matrix({16, 32});
    auto w = Int8Matrix({32, 16});
    auto vectorInput = Int8Matrix({32});
    TensorDesc scale({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc vectorOut({16}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ(QueryBroadcastWorkspace(vectorInput, w, nullptr, scale, out, 0, workspace), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(QueryBroadcastWorkspace(x, vectorInput, nullptr, scale, out, 0, workspace), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(QueryBroadcastWorkspace(x, w, nullptr, scale, vectorOut, 0, workspace), ACLNN_ERR_PARAM_INVALID);
}

INSTANTIATE_TEST_SUITE_P(Ascend950, QuantV5ArchTest, testing::Values(Ops::Base::DAV_3510));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, QuantV5ArchTest, testing::Values(Ops::Base::DAV_9201));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, QuantV5ArchTest, testing::Values(Ops::Base::DAV_9202));

class QuantV5Tcg950Test : public testing::Test {
protected:
    NpuArchManager arch{Ops::Base::DAV_3510};

    aclnnStatus Query(int64_t k, int64_t group, aclDataType yScaleType = ACL_UINT64, const aclTensor* bias = nullptr,
                      aclDataType scaleType = ACL_FLOAT16)
    {
        auto x = TensorDesc({16, k}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
        auto w = TensorDesc({16, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
        auto scale = TensorDesc({16, (k + 31) / 32}, scaleType, ACL_FORMAT_ND).ToAclType();
        auto yScale = TensorDesc({1, 16}, yScaleType, ACL_FORMAT_ND).ToAclType();
        auto out = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnQuantMatmulV5GetWorkspaceSize(x.get(), w.get(), nullptr, scale.get(), yScale.get(), nullptr,
                                                         nullptr, nullptr, bias, false, true, group, out.get(),
                                                         &workspace, &executor);
        if (status == ACLNN_SUCCESS) {
            EXPECT_NE(executor, nullptr);
        }
        delete executor;
        EXPECT_EQ(yScale->GetDataType(), static_cast<op::DataType>(yScaleType));
        return status;
    }
};

TEST_F(QuantV5Tcg950Test, KMustBeAlignedAndGreaterThanOneGroup)
{
    EXPECT_EQ(Query(32, 32), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Query(48, 32), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Query(64, 32), ACLNN_SUCCESS);
    EXPECT_EQ(Query(96, 32), ACLNN_SUCCESS);
}

TEST_F(QuantV5Tcg950Test, PackedGroupAxesMustBePaired)
{
    constexpr int64_t groupM = 1LL << 32;
    constexpr int64_t groupN = 1LL << 16;
    EXPECT_EQ(Query(64, groupM | groupN | 32), ACLNN_SUCCESS);
    EXPECT_EQ(Query(64, groupM | 32), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Query(64, groupN | 32), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Query(64, groupM | groupN | 16), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantV5Tcg950Test, SignedYScaleUsesLocalView)
{
    EXPECT_EQ(Query(64, 32, ACL_INT64), ACLNN_SUCCESS);
    EXPECT_EQ(Query(64, 32, ACL_FLOAT), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantV5Tcg950Test, RejectsBiasAndMismatchedScaleType)
{
    auto bias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Query(64, 32, ACL_UINT64, bias.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Query(64, 32, ACL_UINT64, nullptr, ACL_BF16), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantV5Tcg950Test, ValidatesPerChannelAndGroupAxesIndependently)
{
    auto x = TensorDesc({16, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ToAclType();
    auto w = TensorDesc({32, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
    auto y = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto query = [&](const vector<int64_t>& scaleShape, const vector<int64_t>& outputScaleShape) {
        auto scale = TensorDesc(scaleShape, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto outputScale = TensorDesc(outputScaleShape, ACL_UINT64, ACL_FORMAT_ND).ToAclType();
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnQuantMatmulV5GetWorkspaceSize(x.get(), w.get(), nullptr, scale.get(), outputScale.get(),
                                                         nullptr, nullptr, nullptr, nullptr, false, true, 32, y.get(),
                                                         &workspace, &executor);
        delete executor;
        return status;
    };
    EXPECT_EQ(query({32, 2}, {1, 32}), ACLNN_SUCCESS);
    EXPECT_EQ(query({32, 1}, {1, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(query({31, 2}, {1, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(query({32}, {1, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(query({32, 2}, {2, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(query({32, 2}, {1, 31}), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_arch92, RejectsNdA8W4BeforeQuantization)
{
    for (auto arch : {Ops::Base::DAV_9201, Ops::Base::DAV_9202}) {
        NpuArchManager archManager(arch);
        SCOPED_TRACE(static_cast<int>(arch));
        TensorDesc scale({32}, ACL_UINT64, ACL_FORMAT_ND);
        TensorDesc out({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
        uint64_t workspace = 0;
        for (auto dtype : {ACL_INT4, ACL_INT32}) {
            SCOPED_TRACE(dtype);
            TensorDesc w({64, dtype == ACL_INT4 ? 32 : 4}, dtype, ACL_FORMAT_ND);
            EXPECT_EQ(QueryBroadcastWorkspace(Int8Matrix({16, 64}), w, nullptr, scale, out, 0, workspace),
                      ACLNN_ERR_PARAM_INVALID);
        }
        TensorDesc x({16, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
        TensorDesc w({64, 32}, ACL_HIFLOAT4, ACL_FORMAT_ND);
        EXPECT_EQ(QueryBroadcastWorkspace(x, w, nullptr, scale, out, 32, workspace), ACLNN_ERR_PARAM_INVALID);
    }
}
} // namespace
