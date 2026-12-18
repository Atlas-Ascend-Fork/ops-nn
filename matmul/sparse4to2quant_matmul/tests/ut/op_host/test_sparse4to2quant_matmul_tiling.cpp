/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <stdlib.h>

#include <mutex>
#include <optional>
#include <iostream>
#include <fstream>
#include <thread>
#include <vector>

#include "log/log.h"
#include "nlohmann/json.hpp"

#define protected public
#define private public
#include "op_host/tiling_templates_registry.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../op_host/op_tiling/sparse4to2quant_matmul_tiling.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;

class Sparse4to2QuantMatmulTilingTestParam {
public:
    void Prepare(Sparse4to2QuantMatmulCompileInfo& compileInfo) const;
    void InvokeTilingFunc(Sparse4to2QuantMatmulCompileInfo& compileInfo, const gert::Shape* xScaleOverride = nullptr,
                          const gert::Shape* weightScaleOverride = nullptr, const gert::Shape* biasOverride = nullptr,
                          const gert::Shape* indexOverride = nullptr) const;
    void Test() const;
    void InitMatrixShapes(gert::StorageShape& x, gert::StorageShape& weight, gert::StorageShape& index,
                          gert::StorageShape& output) const;
    std::string socVersion;
    std::string caseName;
    std::string kernelUtDir;
    std::string prefix;
    int64_t coreNum;
    int64_t x1Dim;
    int64_t x2Dim;
    int64_t yDim;
    int64_t m;
    int64_t k;
    int64_t n;
    int64_t pertokenFlag;
    bool biasFlag;
    int64_t quantMode;
    ge::DataType xDtype;
    ge::DataType sparseWeightDtype;
    ge::DataType indexDtype;
    ge::DataType xScaleDtype;
    ge::DataType sparseWeightScaleDtype;
    ge::DataType biasDtype;
    ge::DataType yDtype;
    ge::Format x1Format;
    ge::Format x2Format;
    std::optional<gert::Shape> weightStorage;
    std::optional<gert::StorageShape> outputOverride;

    // output
    bool result; // false means tiling fail
    uint32_t numBlocks;
    uint64_t tilingKey;
    std::string tilingData;
    bool tilingStub; // 是否tililg打桩，只给kernel的用例，此时tiling ut里不校验tiling出参
};

#define GET_API_TILING_VALUE(obj, fieldName) *(int32_t*)(obj.data_ptr_ + obj.fieldName##_offset_)

static string TilingData2Str(const void* tilingData, size_t tilingSize)
{
    string result;
    for (size_t i = 0; i < tilingSize; i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tilingData)[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

static gert::Shape TransNd2Nz(const gert::Shape& inShape)
{
    gert::Shape outShape;
    for (size_t idx = 0; idx < inShape.GetDimNum() - 2; ++idx) {
        outShape.AppendDim(inShape.GetDim(idx));
    }

    int64_t m = inShape.GetDim(inShape.GetDimNum() - 2);
    int64_t n = inShape.GetDim(inShape.GetDimNum() - 1);
    outShape.AppendDim((n + 31) / 32);
    outShape.AppendDim((m + 15) / 16);
    outShape.AppendDim(16);
    outShape.AppendDim(32);
    return outShape;
}

class TestSparse4to2QuantMatmulTiling : public testing::TestWithParam<Sparse4to2QuantMatmulTilingTestParam> {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

static void SplitStr2Vec(const string& input, const string& delimiter, vector<string>& output)
{
    auto delimiterLen = delimiter.size();
    std::string::size_type currPos = 0;
    std::string::size_type nextPos = input.find(delimiter, currPos);
    while (nextPos != std::string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + delimiterLen;
        nextPos = input.find(delimiter, currPos);
    }

    if (currPos < input.size()) {
        output.emplace_back(input.substr(currPos));
    }
}

static void InitPlatformInfo(const std::string& socVersion, gert::TilingContext* tilingContext, string& compileInfoStr,
                             int64_t coreNum = -1)
{
    map<string, string> soc_version_infos = {
        {"SoC_version", socVersion},
    };
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 201326592, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    if (socVersion.compare("Ascend310P3") == 0) {
        compileInfoStr = R"({
        "hardware_info": {"load3d_constraints": "1",
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "UB_SIZE": 262144, "L2_SIZE": 16777216, "L1_SIZE": 1048576,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 8,
                          "ai_core_cnt": 8, "vector_core_cnt": 47, "core_type_list": "AiCore,VectorCore"}
                          })";
    } else if (socVersion.compare("Ascend910B4") == 0) {
        compileInfoStr = R"({
            "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                            "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 196352, "L2_SIZE": 201326592, "L1_SIZE": 524032,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 20,
                            "cube_core_cnt": 20, "vector_core_cnt": 40, "core_type_list": "CubeCore,VectorCore"}
                            })";
    }
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    if (socVersion.compare("Ascend310P3") == 0) {
        aicoreSpec["cube_freq"] = "1000";
    } else if (socVersion.compare("Ascend910B4") == 0) {
        aicoreSpec["cube_freq"] = "1650";
    }

    if (coreNum > 0) {
        socInfos["ai_core_cnt"] = std::to_string(coreNum);
        socInfos["cube_core_cnt"] = std::to_string(coreNum);
        socInfos["vector_core_cnt"] = std::to_string(coreNum * 2);
    }

    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
}

static std::vector<Sparse4to2QuantMatmulTilingTestParam> GetParams(const std::string& socVersion)
{
    std::vector<Sparse4to2QuantMatmulTilingTestParam> params;
    std::string rootPath(GetExeDirPath() + "../../../../");
    std::string casePath(rootPath + "matmul/sparse4to2quant_matmul/tests/ut/op_host/test_sparse4to2quant_matmul.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
        return params;
    }

    const map<string, ge::Format> formatMap = {{"ND", ge::FORMAT_ND}, {"FRACTAL_NZ", ge::FORMAT_FRACTAL_NZ}};
    map<string, ge::DataType> dtypeMap = {
        {"FLOAT16", ge::DT_FLOAT16}, {"FLOAT", ge::DT_FLOAT},    {"BF16", ge::DT_BF16},   {"INT8", ge::DT_INT8},
        {"INT4", ge::DT_INT4},       {"UINT64", ge::DT_UINT64},  {"INT32", ge::DT_INT32}, {"INT64", ge::DT_INT64},
        {"UINT8", ge::DT_UINT8},     {"NULL", ge::DT_UNDEFINED},
    };

    std::string line;
    // skip csv header line
    std::getline(csvData, line);
    while (std::getline(csvData, line)) {
        std::vector<std::string> testParam;
        SplitStr2Vec(line, ",", testParam);
        if (testParam.size() < 28UL) {
            continue;
        }

        Sparse4to2QuantMatmulTilingTestParam param;
        size_t idx = 0UL;
        param.socVersion = testParam[idx++];
        if (param.socVersion != socVersion) {
            continue;
        }

        param.caseName = testParam[idx++];
        param.kernelUtDir = testParam[idx++];
        param.prefix = testParam[idx++];
        auto coreNum = testParam[idx++];
        if (coreNum.empty()) {
            param.coreNum = -1;
        } else {
            param.coreNum = stol(coreNum);
        }
        param.x1Dim = stol(testParam[idx++]);
        param.x2Dim = stol(testParam[idx++]);
        param.yDim = stol(testParam[idx++]);
        param.m = stol(testParam[idx++]);
        param.k = stol(testParam[idx++]);
        param.n = stol(testParam[idx++]);
        param.pertokenFlag = stol(testParam[idx++]);
        param.biasFlag = stol(testParam[idx++]);
        param.quantMode = stol(testParam[idx++]);

        param.xDtype = dtypeMap[testParam[idx++]];
        param.sparseWeightDtype = dtypeMap[testParam[idx++]];
        param.indexDtype = dtypeMap.at(testParam[idx++]);
        param.xScaleDtype = dtypeMap[testParam[idx++]];
        param.sparseWeightScaleDtype = dtypeMap[testParam[idx++]];
        param.biasDtype = dtypeMap[testParam[idx++]];
        param.yDtype = dtypeMap[testParam[idx++]];
        param.x1Format = formatMap.at(testParam[idx++]);
        param.x2Format = formatMap.at(testParam[idx++]);

        param.result = (strcasecmp(testParam[idx++].c_str(), "true") == 0);
        param.numBlocks = stol(testParam[idx++]);
        param.tilingKey = stol(testParam[idx++]);
        param.tilingData = testParam[idx++];
        param.tilingStub = (strcasecmp(testParam[idx++].c_str(), "true") == 0);
        params.push_back(param);
    }

    return params;
}

void Sparse4to2QuantMatmulTilingTestParam::InitMatrixShapes(gert::StorageShape& x, gert::StorageShape& weight,
                                                            gert::StorageShape& index, gert::StorageShape& output) const
{
    x.MutableOriginShape() = gert::Shape({m, k});
    x.MutableOriginShape().SetDimNum(x1Dim);
    x.MutableStorageShape() = x.GetOriginShape();
    weight.MutableOriginShape() = gert::Shape({n, (k + 7) / 8 * 4});
    weight.MutableStorageShape() = weightStorage.value_or(TransNd2Nz(weight.GetOriginShape()));
    weight.MutableOriginShape().SetDimNum(x2Dim);
    index.MutableOriginShape() = gert::Shape({n, (k + 7) / 8});
    index.MutableStorageShape() = gert::Shape({(k + 63) / 64, (n + 15) / 16, 16, 8});
    output.MutableOriginShape() = gert::Shape({m, n});
    output.MutableOriginShape().SetDimNum(yDim);
    output.MutableStorageShape() = output.GetOriginShape();
    if (outputOverride) {
        output = *outputOverride;
    }
}

void Sparse4to2QuantMatmulTilingTestParam::Prepare(Sparse4to2QuantMatmulCompileInfo& compileInfo) const
{
    gert::StorageShape xShape;
    gert::StorageShape sparseWeightShape;
    gert::StorageShape indexShape;
    gert::StorageShape xScaleShape;
    gert::StorageShape sparseWeightscaleShape;
    gert::StorageShape biasShape;
    gert::StorageShape outputShape;

    InitMatrixShapes(xShape, sparseWeightShape, indexShape, outputShape);
    xScaleShape.MutableStorageShape() = gert::Shape({m});
    sparseWeightscaleShape.MutableStorageShape() = gert::Shape({n});
    biasShape.MutableStorageShape() = gert::Shape({n});
    xScaleShape.MutableOriginShape() = xScaleShape.MutableStorageShape();
    sparseWeightscaleShape.MutableOriginShape() = sparseWeightscaleShape.MutableStorageShape();
    biasShape.MutableOriginShape() = biasShape.MutableStorageShape();

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    std::string opType("Sparse4to2QuantMatmul");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(rawTilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(6, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&xShape, &sparseWeightShape, &indexShape, &xScaleShape, &sparseWeightscaleShape, &biasShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, x1Format)
                      .NodeInputTd(1, sparseWeightDtype, ge::FORMAT_ND, x2Format)
                      .NodeInputTd(2, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, xScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, sparseWeightScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(yDtype)}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    string compileInfoStr;
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    InitPlatformInfo(socVersion, tilingContext, compileInfoStr, coreNum);

    auto kernelHold = gert::KernelRunContextFaker()
                          .KernelIONum(2, 1)
                          .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                          .Outputs({&compileInfo})
                          .Build();

    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);
    ASSERT_EQ(tilingParseFunc(kernelHold.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

void Sparse4to2QuantMatmulTilingTestParam::InvokeTilingFunc(Sparse4to2QuantMatmulCompileInfo& compileInfo,
                                                            const gert::Shape* xScaleOverride,
                                                            const gert::Shape* weightScaleOverride,
                                                            const gert::Shape* biasOverride,
                                                            const gert::Shape* indexOverride) const
{
    gert::StorageShape xShape;
    gert::StorageShape sparseWeightShape;
    gert::StorageShape indexShape;
    gert::StorageShape xScaleShape;
    gert::StorageShape sparseWeightscaleShape;
    gert::StorageShape biasShape;
    gert::StorageShape outputShape;

    SCOPED_TRACE(socVersion + " " + caseName);

    InitMatrixShapes(xShape, sparseWeightShape, indexShape, outputShape);
    if (indexOverride != nullptr) {
        indexShape.MutableStorageShape() = *indexOverride;
    }
    xScaleShape.MutableStorageShape() = xScaleOverride != nullptr ? *xScaleOverride : gert::Shape({m});
    sparseWeightscaleShape.MutableStorageShape() = weightScaleOverride != nullptr ? *weightScaleOverride :
                                                                                    gert::Shape({n});
    biasShape.MutableStorageShape() = biasOverride != nullptr ? *biasOverride : gert::Shape({n});
    xScaleShape.MutableOriginShape() = xScaleShape.MutableStorageShape();
    sparseWeightscaleShape.MutableOriginShape() = sparseWeightscaleShape.MutableStorageShape();
    biasShape.MutableOriginShape() = biasShape.MutableStorageShape();

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    std::string opType("Sparse4to2QuantMatmul");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(rawTilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    const bool hasXScale = xScaleDtype != ge::DT_UNDEFINED;
    const bool hasWeightScale = sparseWeightScaleDtype != ge::DT_UNDEFINED;
    gert::TilingContextFaker faker;
    faker.IrInstanceNum({1, 1, 1, hasXScale, hasWeightScale, biasFlag}, {1})
        .NodeInputTd(0, xDtype, ge::FORMAT_ND, x1Format)
        .NodeInputTd(1, sparseWeightDtype, ge::FORMAT_ND, x2Format)
        .NodeInputTd(2, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    std::vector<gert::StorageShape*> shapes{&xShape, &sparseWeightShape, &indexShape};
    if (hasXScale) {
        faker.NodeInputTd(shapes.size(), xScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        shapes.push_back(&xScaleShape);
    }
    if (hasWeightScale) {
        faker.NodeInputTd(shapes.size(), sparseWeightScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        shapes.push_back(&sparseWeightscaleShape);
    }
    if (biasFlag) {
        faker.NodeInputTd(shapes.size(), biasDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        shapes.push_back(&biasShape);
    }
    auto holder = faker.InputShapes(shapes)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(yDtype)}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    string compileInfoStr;
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    if (result) {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
        const auto* data = reinterpret_cast<const SparseQmm::Sparse4to2QuantMatmulTilingData*>(
            tilingContext->GetRawTilingData()->GetData());
        EXPECT_EQ(data->matmulTiling.M, m);
        EXPECT_EQ(data->matmulTiling.N, n);
        EXPECT_EQ(data->params.xScaleDim, m);
        EXPECT_EQ(data->params.weightScaleDim,
                  weightScaleOverride != nullptr ? weightScaleOverride->GetShapeSize() : n);
        if (tilingStub) {
            return;
        }
        ASSERT_EQ(tilingContext->GetTilingKey(), tilingKey);
        ASSERT_EQ(tilingContext->GetBlockDim(), numBlocks);
    } else {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
    }
}

void Sparse4to2QuantMatmulTilingTestParam::Test() const
{
    Sparse4to2QuantMatmulCompileInfo compileInfo;
    Prepare(compileInfo);
    InvokeTilingFunc(compileInfo);
}

TEST_P(TestSparse4to2QuantMatmulTiling, generalTest) { GetParam().Test(); }

TEST(Sparse4to2QuantMatmulTilingValidation, XScaleMustMatchRows)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.result = false;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        // The CSV fixes x_scale to {m}; these cases exercise invalid independent element counts.
        for (const auto& shape : {gert::Shape({}), gert::Shape({0}), gert::Shape({-1}), gert::Shape({1}),
                                  gert::Shape({param.m - 1}), gert::Shape({param.m + 1}), gert::Shape({1, param.m - 1}),
                                  gert::Shape({param.m, 2}), gert::Shape({65536, 65536})}) {
            SCOPED_TRACE(testing::Message()
                         << soc << ", rank=" << shape.GetDimNum() << ", elements=" << shape.GetShapeSize());
            param.InvokeTilingFunc(compileInfo, &shape);
        }
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, XScaleAcceptsOneValuePerRow)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.result = true;
        param.tilingStub = true;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        for (int64_t rows : {1, 64}) {
            SCOPED_TRACE(testing::Message() << soc << ", M=" << rows);
            param.m = rows;
            const gert::Shape shape({rows});
            param.InvokeTilingFunc(compileInfo, &shape);
        }
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, WeightScaleAndBiasMustMatchColumns)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.result = false;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        for (const auto& shape :
             {gert::Shape({0}), gert::Shape({-1}), gert::Shape({param.n - 1}), gert::Shape({param.n + 1}),
              gert::Shape({1, param.n - 1}), gert::Shape({param.n, 2}), gert::Shape({65536, 65536})}) {
            SCOPED_TRACE(testing::Message()
                         << soc << ", rank=" << shape.GetDimNum() << ", elements=" << shape.GetShapeSize());
            param.InvokeTilingFunc(compileInfo, nullptr, &shape);
            param.InvokeTilingFunc(compileInfo, nullptr, nullptr, &shape);
        }
        const gert::Shape scalar({1});
        param.InvokeTilingFunc(compileInfo, nullptr, nullptr, &scalar);
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, ScalarWeightScaleAndAbsentBiasRemainValid)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.result = true;
        param.tilingStub = true;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        const gert::Shape scalar({1});
        for (bool hasBias : {false, true}) {
            SCOPED_TRACE(testing::Message() << soc << ", bias=" << hasBias);
            param.biasFlag = hasBias;
            param.InvokeTilingFunc(compileInfo, nullptr, &scalar);
            param.InvokeTilingFunc(compileInfo);
        }
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, SingletonDimensionsPreserveVectorInputs)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.result = true;
        param.tilingStub = true;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        for (bool scalarWeight : {false, true}) {
            const gert::Shape weightScale({scalarWeight ? 1 : param.n, 1});
            const gert::Shape bias({1, param.n});
            for (const auto& xScale :
                 {gert::Shape({param.m, 1}), gert::Shape({1, param.m}), gert::Shape({1, param.m, 1})}) {
                SCOPED_TRACE(testing::Message()
                             << soc << ", scalar weight=" << scalarWeight << ", x_scale rank=" << xScale.GetDimNum());
                param.InvokeTilingFunc(compileInfo, &xScale, &weightScale, &bias);
            }
        }
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, IndexStorageMustCoverPackedWeight)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.tilingStub = true;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        const int64_t requiredSize = ((param.k + 63) / 64) * ((param.n + 15) / 16) * 16 * 8;
        for (int64_t size : {0L, 1L, requiredSize - 1, requiredSize, requiredSize + 128}) {
            SCOPED_TRACE(testing::Message() << soc << ", index storage elements=" << size);
            param.result = size >= requiredSize;
            const gert::Shape storage({size});
            param.InvokeTilingFunc(compileInfo, nullptr, nullptr, nullptr, &storage);
        }
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, WeightStorageIncludesNzPadding)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.k = 65;
        param.n = 17;
        param.tilingStub = true;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        constexpr int64_t required = 2 * 2 * 16 * 32;
        for (int64_t size : {0L, 17L * 36, required - 1, required, required + 1}) {
            SCOPED_TRACE(testing::Message() << soc << ", weight storage elements=" << size);
            param.weightStorage = gert::Shape({size});
            param.result = size >= required;
            param.InvokeTilingFunc(compileInfo);
        }
        param.result = false;
        param.weightStorage = gert::Shape({INT64_MAX, 2});
        param.InvokeTilingFunc(compileInfo);
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, OutputRequiresLogicalShapeAndSufficientStorage)
{
    const auto params = GetParams("Ascend910B2");
    ASSERT_FALSE(params.empty());
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        auto param = params.front();
        param.socVersion = soc;
        param.tilingStub = true;
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        param.Prepare(compileInfo);
        const gert::Shape expected({param.m, param.n});
        auto& output = param.outputOverride.emplace();
        param.result = false;
        output.MutableStorageShape() = expected;
        for (const auto& wrong : {gert::Shape({param.n, param.m}), gert::Shape({param.m - 1, param.n}),
                                  gert::Shape({param.m, param.n - 1})}) {
            output.MutableOriginShape() = wrong;
            param.InvokeTilingFunc(compileInfo);
        }
        output.MutableOriginShape() = expected;
        for (const auto& storage :
             {gert::Shape({param.m - 1, param.n}), gert::Shape({param.m, param.n - 1}), gert::Shape({INT64_MAX, 2})}) {
            output.MutableStorageShape() = storage;
            param.InvokeTilingFunc(compileInfo);
        }
        param.result = true;
        for (const auto& storage : {gert::Shape({param.m * param.n}), gert::Shape({param.m + 1, param.n})}) {
            output.MutableStorageShape() = storage;
            param.InvokeTilingFunc(compileInfo);
        }
    }
}

TEST(Sparse4to2QuantMatmulTilingValidation, KDimensionsFitMatmulInterface)
{
    Sparse4to2QuantMatmulTiling tiling(nullptr);
    tiling.inputParams_.opName = "Sparse4to2QuantMatmul";
    tiling.inputParams_.mSize = 16;
    tiling.inputParams_.nSize = 16;
    const int64_t cases[][3] = {{7, 4, true},
                                {64, 32, true},
                                {513, 256, false},
                                {65535, 32768, true},
                                {65536, 32768, false},
                                {2147483647LL, 1073741824LL, false},
                                {0, 0, false},
                                {-8, -4, false},
                                {2147483648LL, 1073741824LL, false},
                                {8, 2147483652LL, false}};
    for (const auto& param : cases) {
        SCOPED_TRACE(testing::Message() << param[0] << "," << param[1]);
        tiling.inputParams_.kaSize = param[0];
        tiling.inputParams_.kbSize = param[1];
        EXPECT_EQ(tiling.CheckInputK(param[0], param[1]), static_cast<bool>(param[2]));
    }
}

TEST(Sparse4to2QuantMatmulTilingFailure, MatmulInitializationFailureIsReturned)
{
    for (const auto* soc : {"Ascend910B2", "Ascend910_9391"}) {
        SCOPED_TRACE(soc);
        const auto params = GetParams(soc);
        ASSERT_FALSE(params.empty());
        Sparse4to2QuantMatmulCompileInfo compileInfo{};
        params.front().Prepare(compileInfo);
        gert::StorageShape xShape{{16, 0}, {16, 0}};
        gert::StorageShape weightShape{{16, 0}, {16, 0}};
        gert::StorageShape outputShape{{16, 16}, {16, 16}};
        auto rawTilingData = gert::TilingData::CreateCap(4096);
        auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
        auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
        fe::PlatFormInfos platformInfo;
        platformInfo.Init();
        auto holder = gert::TilingContextFaker()
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes({&xShape, &weightShape})
                          .OutputShapes({&outputShape})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                          .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .TilingData(rawTilingData.get())
                          .Workspace(workspace)
                          .SetOpType("Sparse4to2QuantMatmul")
                          .Build();
        auto* context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        Sparse4to2QuantMatmulTiling tiling(context);
        tiling.compileInfo_ = compileInfo;
        tiling.aicoreParams_.aicNum = compileInfo.aicNum;
        tiling.aicoreParams_.ubSize = compileInfo.ubSize;
        tiling.inputParams_.opName = "Sparse4to2QuantMatmul";
        tiling.inputParams_.mSize = 16;
        tiling.inputParams_.nSize = 16;
        // Exercise the internal failure path that AnalyzeInputs normally rejects before DoOpTiling.
        tiling.inputParams_.kaSize = 0;
        matmul_tiling::MultiCoreMatmulTiling mm;
        ASSERT_FALSE(tiling.InitTilingData(mm));
        EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_FAILED);
    }
}

INSTANTIATE_TEST_CASE_P(QUANTMM910B, TestSparse4to2QuantMatmulTiling, testing::ValuesIn(GetParams("Ascend910B2")));
INSTANTIATE_TEST_CASE_P(QUANTMM910_93, TestSparse4to2QuantMatmulTiling, testing::ValuesIn(GetParams("Ascend910_9391")));
INSTANTIATE_TEST_CASE_P(QUANTMM910B4, TestSparse4to2QuantMatmulTiling, testing::ValuesIn(GetParams("Ascend910B4")));

static void ThreadFunc(const Sparse4to2QuantMatmulTilingTestParam* params, size_t testcaseNum, size_t threadIdx,
                       size_t threadNum)
{
    int32_t logLevel = 0;
    int32_t enableEvent = 0;
    for (size_t idx = threadIdx; idx < testcaseNum; idx += threadNum) {
        params[idx].Test();
    }
}

namespace {
mutex sparseQuantMatmulcompileMutex;
}

static void ThreadFuncPrepare(const Sparse4to2QuantMatmulTilingTestParam* params, size_t testcaseNum, size_t threadIdx,
                              size_t threadNum, map<size_t, Sparse4to2QuantMatmulCompileInfo>& compileInfos)
{
    if (threadIdx >= testcaseNum)
        return;
    int32_t logLevel = 0;
    int32_t enableEvent = 0;
    Sparse4to2QuantMatmulCompileInfo compileInfo;
    params[threadIdx].Prepare(compileInfo);

    {
        lock_guard<mutex> lock(sparseQuantMatmulcompileMutex);
        compileInfos[threadIdx] = compileInfo;
    }
}

static void ThreadFuncInvokeTilingFunc(const Sparse4to2QuantMatmulTilingTestParam* params, size_t testcaseNum,
                                       size_t threadIdx, size_t threadNum,
                                       Sparse4to2QuantMatmulCompileInfo& compileInfo)
{
    if (threadIdx >= testcaseNum)
        return;
    int32_t logLevel = 0;
    int32_t enableEvent = 0;
    params[threadIdx].InvokeTilingFunc(compileInfo);
}

static void TestMultiThread(const Sparse4to2QuantMatmulTilingTestParam* params, size_t testcaseNum, size_t threadNum)
{
    std::thread threads[threadNum];
    for (size_t idx = 0; idx < threadNum; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcaseNum, idx, threadNum);
    }

    for (size_t idx = 0; idx < threadNum; ++idx) {
        threads[idx].join();
    }
}

static void TestMultiThreadSeparate(const Sparse4to2QuantMatmulTilingTestParam* params, size_t testcaseNum,
                                    size_t threadNum)
{
    std::thread threads[threadNum];
    map<size_t, Sparse4to2QuantMatmulCompileInfo> compileInfos;
    for (size_t idx = 0; idx < threadNum; ++idx) {
        threads[idx] = std::thread(ThreadFuncPrepare, params, testcaseNum, idx, threadNum, std::ref(compileInfos));
    }

    for (size_t idx = 0; idx < threadNum; ++idx) {
        threads[idx].join();
    }

    std::thread threadsInvoke[threadNum];
    for (size_t idx = 0; idx < threadNum; ++idx) {
        threadsInvoke[idx] = std::thread(ThreadFuncInvokeTilingFunc, params, testcaseNum, idx, threadNum,
                                         std::ref(compileInfos[idx]));
    }

    for (size_t idx = 0; idx < threadNum; ++idx) {
        threadsInvoke[idx].join();
    }
}
