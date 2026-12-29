/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "securec.h"
#include "../../../../op_host/arch35/max_pool_grad_with_argmax_v3_tiling_base.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
constexpr int64_t DEFAULT_UB_SIZE = 245760;
constexpr size_t UB_SIZE_DIGITS = 6;
} // namespace

class MaxPoolGradWithArgmaxV3Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolGradWithArgmaxV3Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPoolGradWithArgmaxV3Tiling TearDown" << std::endl; }
};

// Enumerate forward windows intersecting a backward-output tile, independently of host sizing.
static int64_t MaxRequiredPooledSpan(int64_t outputSize, int64_t outputInner, int64_t pooledSize, int64_t kernel,
                                     int64_t stride, int64_t pad, int64_t dilation)
{
    int64_t maxSpan = 0;
    for (int64_t begin = 0; begin < outputSize; begin += outputInner) {
        const int64_t end = std::min(begin + outputInner, outputSize);
        int64_t first = pooledSize;
        int64_t last = -1;
        for (int64_t pooled = 0; pooled < pooledSize; ++pooled) {
            const int64_t windowBegin = pooled * stride - pad;
            const int64_t windowEnd = windowBegin + (kernel - 1) * dilation;
            if (windowBegin < end && windowEnd >= begin) {
                first = std::min(first, pooled);
                last = pooled;
            }
        }
        maxSpan = std::max(maxSpan, last - first + 1);
    }
    return maxSpan;
}

static void CheckNchwBufferCapacity(gert::TilingContext* context, ge::DataType dtype, ge::DataType indexDtype,
                                    int64_t expectedIsPad)
{
    using TilingData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
    const auto* raw = context->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_GE(raw->GetDataSize(), sizeof(TilingData));
    TilingData data;
    ASSERT_EQ(memcpy_s(&data, sizeof(data), raw->GetData(), sizeof(data)), EOK);
    ASSERT_GT(data.hOutputInner, 0);
    ASSERT_GT(data.wOutputInner, 0);
    const int64_t gradBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const int64_t indexBytes = indexDtype == ge::DT_INT64 ? 8 : 4;
    const int64_t alignElements = std::max(32 / gradBytes, 32 / indexBytes);
    const int64_t rows = MaxRequiredPooledSpan(data.hOutput, data.hOutputInner, data.hArgmax, data.hKernel,
                                               data.hStride, data.padH, data.dilationH);
    const int64_t cols = MaxRequiredPooledSpan(data.wOutput, data.wOutputInner, data.wArgmax, data.wKernel,
                                               data.wStride, data.padW, data.dilationW);
    const int64_t alignedCols = (cols + alignElements - 1) / alignElements * alignElements;
    const int64_t requiredElements = data.highAxisInner * rows * alignedCols;
    EXPECT_GE(data.gradBufferSize, requiredElements * gradBytes);
    EXPECT_GE(data.argmaxBufferSize, requiredElements * indexBytes);
    if (expectedIsPad >= 0) {
        EXPECT_EQ(data.isPad, expectedIsPad);
    }
}

static void ExecuteTestCase(gert::StorageShape xShape, gert::StorageShape yShape, gert::StorageShape gradShape,
                            gert::StorageShape argmaxShape, std::vector<int64_t> ksize, std::vector<int64_t> strides,
                            std::vector<int64_t> pads, std::vector<int64_t> dilation, ge::DataType dtype,
                            int64_t index_dtype, ge::DataType index_dtype_enum, bool ceil_mode, std::string data_format,
                            uint64_t except_tilingkey, std::string expect, bool verifyNchwBuffers = false,
                            int64_t expectedIsPad = -1, int64_t ubSize = DEFAULT_UB_SIZE,
                            ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}
                           })";
    auto ubPos = compile_info_string.find(std::to_string(DEFAULT_UB_SIZE));
    ASSERT_NE(ubPos, std::string::npos);
    compile_info_string.replace(ubPos, UB_SIZE_DIGITS, std::to_string(ubSize));
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::MaxPoolGradWithArgmaxCompileInfo compile_info;

    std::string op_type("MaxPoolGradWithArgmaxV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, index_dtype_enum, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(index_dtype)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(ceil_mode)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
    if (expectedStatus != ge::GRAPH_SUCCESS) {
        return;
    }
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, except_tilingkey);
    if (verifyNchwBuffers) {
        CheckNchwBufferCapacity(tiling_context, dtype, index_dtype_enum, expectedIsPad);
    }
    //    auto tilingData = tiling_context->GetRawTilingData();
    //    ASSERT_NE(tilingData, nullptr);
    //    auto tiling_data_result = to_string<int64_t>(tilingData->GetData(), tilingData->GetDataSize());
    //    std::cout<<tiling_data_result<<std::endl;
    //    EXPECT_EQ(tiling_data_result, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test1)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    ;
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 301;
    std::string
        expect = "1 1 64 64 64 64 64 64 0 0 1 1 1 1 6 64 64 1 64 64 1 1 1 6 61440 30720 30720 1 1 1 1 1 1 1 1 1 1 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test2)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 301;
    std::string
        expect = "1 1 64 64 64 64 64 64 0 0 1 1 1 1 6 64 64 1 64 64 1 1 1 6 61440 20480 40960 1 1 1 1 1 1 1 1 1 1 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test3)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_BF16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 301;
    std::string
        expect = "1 1 64 64 64 64 64 64 0 0 1 1 1 1 6 64 64 1 64 64 1 1 1 6 61440 20480 40960 1 1 1 1 1 1 1 1 1 1 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test4)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType dtype_index = ge::DT_INT64;
    int64_t index_dtype = 9;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 301;
    std::string
        expect = "1 1 64 64 64 64 64 64 0 0 1 1 1 1 6 64 64 1 64 64 1 1 1 6 61440 20480 40960 1 1 1 1 1 1 1 1 1 1 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test5)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT64;
    int64_t index_dtype = 9;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 301;
    std::string
        expect = "1 1 64 64 64 64 64 64 0 0 1 1 1 1 6 64 64 1 64 64 1 1 1 6 61440 12288 49152 1 1 1 1 1 1 1 1 1 1 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test6)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_BF16;
    ge::DataType dtype_index = ge::DT_INT64;
    int64_t index_dtype = 9;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 301;
    std::string
        expect = "1 1 64 64 64 64 64 64 0 0 1 1 1 1 6 64 64 1 64 64 1 1 1 6 61440 12288 49152 1 1 1 1 1 1 1 1 1 1 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test7)
{
    gert::StorageShape xShape = {{33, 12, 2, 22}, {33, 12, 2, 22}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{33, 12, 1, 4}, {33, 12, 1, 4}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 6};
    std::vector<int64_t> strides = {2, 6};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = true;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "1 4 2 22 2 6 2 6 0 0 1 1 6 6 66 2 2 1 22 22 1 2 2 33 1152 384 384 1 1 100 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test8)
{
    gert::StorageShape xShape = {{33, 12, 2, 22}, {33, 12, 2, 22}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{33, 12, 1, 4}, {33, 12, 1, 4}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 6};
    std::vector<int64_t> strides = {2, 6};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = true;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "1 4 2 22 2 6 2 6 0 0 1 1 6 6 66 2 2 1 22 22 1 2 2 33 1536 384 768 1 1 100 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test9)
{
    gert::StorageShape xShape = {{33, 12, 2, 22}, {33, 12, 2, 22}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{33, 12, 1, 4}, {33, 12, 1, 4}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 6};
    std::vector<int64_t> strides = {2, 6};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_BF16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = true;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "1 4 2 22 2 6 2 6 0 0 1 1 6 6 66 2 2 1 22 22 1 2 2 33 1536 384 768 1 1 100 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test10)
{
    gert::StorageShape xShape = {{33, 12, 2, 22}, {33, 12, 2, 22}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{33, 12, 1, 4}, {33, 12, 1, 4}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 6};
    std::vector<int64_t> strides = {2, 6};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType dtype_index = ge::DT_INT64;
    int64_t index_dtype = 9;
    bool ceil_mode = true;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "1 4 2 22 2 6 2 6 0 0 1 1 6 6 66 2 2 1 22 22 1 2 2 33 1152 384 768 1 1 100 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test11)
{
    gert::StorageShape xShape = {{33, 12, 2, 22}, {33, 12, 2, 22}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{33, 12, 1, 4}, {33, 12, 1, 4}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 6};
    std::vector<int64_t> strides = {2, 6};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT64;
    int64_t index_dtype = 9;
    bool ceil_mode = true;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "1 4 2 22 2 6 2 6 0 0 1 1 6 6 66 2 2 1 22 22 1 2 2 33 1536 384 1536 1 1 100 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test12)
{
    gert::StorageShape xShape = {{33, 12, 2, 22}, {33, 12, 2, 22}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{33, 12, 1, 4}, {33, 12, 1, 4}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 6};
    std::vector<int64_t> strides = {2, 6};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_BF16;
    ge::DataType dtype_index = ge::DT_INT64;
    int64_t index_dtype = 9;
    bool ceil_mode = true;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "1 4 2 22 2 6 2 6 0 0 1 1 6 6 66 2 2 1 22 22 1 2 2 33 1536 384 1536 1 1 100 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test13)
{
    gert::StorageShape xShape = {{8421504, 1, 1, 255}, {8421504, 1, 1, 255}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{8421504, 1, 1, 254}, {8421504, 1, 1, 254}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {1, 2};
    std::vector<int64_t> strides = {1, 1};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NCHW_Test14)
{
    gert::StorageShape xShape = {{1, 1, 1, 2147483647}, {1, 1, 1, 2147483647}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {1, 2};
    std::vector<int64_t> strides = {1, 2147483647};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    uint64_t except_tilingkey = 900;
    std::string expect = "";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NHWC_Test1)
{
    gert::StorageShape xShape = {{16, 18, 30, 2}, {16, 18, 30, 2}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{16, 10, 16, 2}, {16, 10, 16, 2}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 2};
    std::vector<int64_t> strides = {2, 2};
    std::vector<int64_t> pads = {1, 1};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NHWC";
    uint64_t except_tilingkey = 501;
    std::string expect = "10 16 2 18 30 2 2 2 2 1 1 1 1 1 1 16 5 3 4 30 30 1 2 2 1 1 1 64 4800 1792 1792 1 1 501 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NHWC_Test2)
{
    gert::StorageShape xShape = {{16, 18, 30, 2}, {16, 18, 30, 2}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{16, 10, 16, 2}, {16, 10, 16, 2}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 2};
    std::vector<int64_t> strides = {2, 2};
    std::vector<int64_t> pads = {1, 1};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NHWC";
    uint64_t except_tilingkey = 501;
    std::string expect = "10 16 2 18 30 2 2 2 2 1 1 1 1 1 1 16 5 3 4 30 30 1 2 2 1 1 1 64 9600 1792 3328 1 1 501 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NHWC_Test3)
{
    gert::StorageShape xShape = {{16, 18, 30, 200}, {16, 18, 30, 200}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{16, 10, 16, 200}, {16, 10, 16, 200}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {2, 2};
    std::vector<int64_t> strides = {2, 2};
    std::vector<int64_t> pads = {1, 1};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_BF16;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NHWC";
    uint64_t except_tilingkey = 701;
    std::string expect = "10 16 2 18 30 2 2 2 2 1 1 1 1 1 1 16 5 3 4 30 30 1 2 2 1 1 1 64 9600 1792 3328 1 1 701 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, MaxPoolGradWithArgmaxV3Tiling_NHWC_Test4)
{
    gert::StorageShape xShape = {{2, 64, 64, 3}, {2, 64, 64, 3}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape argmaxShape = {{2, 64, 64, 3}, {2, 64, 64, 3}};
    gert::StorageShape gradShape = argmaxShape;
    std::vector<int64_t> ksize = {1, 1};
    std::vector<int64_t> strides = {1, 1};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType dtype_index = ge::DT_INT32;
    int64_t index_dtype = 3;
    bool ceil_mode = false;
    std::string data_format = "NHWC";
    uint64_t except_tilingkey = 800;
    std::string expect = "1 1 3 64 64 64 64 64 64 0 0 1 1 1 1 2 2 2 32 64 64 1 3 3 1 1 1 64 4096 384 384 1 1 800 ";
    ExecuteTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                    dtype_index, ceil_mode, data_format, except_tilingkey, expect);
}

// ==================== OP_LOGE_FOR Error Branch UT Cases ====================

static void ExecuteErrorTestCase(gert::StorageShape xShape, gert::StorageShape yShape, gert::StorageShape gradShape,
                                 gert::StorageShape argmaxShape, std::vector<int64_t> ksize,
                                 std::vector<int64_t> strides, std::vector<int64_t> pads, std::vector<int64_t> dilation,
                                 ge::DataType dtype, int64_t index_dtype, ge::DataType index_dtype_enum, bool ceil_mode,
                                 std::string data_format)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::MaxPoolGradWithArgmaxCompileInfo compile_info;

    std::string op_type("MaxPoolGradWithArgmaxV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, index_dtype_enum, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(index_dtype)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(ceil_mode)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// OP_LOGE_FOR_INVALID_SHAPEDIM: x dim != 4 (line 110)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_x_shapedim)
{
    gert::StorageShape xShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape yShape = {{2, 3, 64}, {2, 3, 64}};
    gert::StorageShape gradShape = {{2, 3, 1}, {2, 3, 1}};
    gert::StorageShape argmaxShape = {{2, 3, 1}, {2, 3, 1}};
    std::vector<int64_t> ksize = {3, 3};
    std::vector<int64_t> strides = {3, 3};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON: x shapeSize <= 0 (line 116)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_x_shapesize_zero)
{
    gert::StorageShape xShape = {{2, 0, 64, 64}, {2, 0, 64, 64}};
    gert::StorageShape yShape = {{2, 0, 64, 64}, {2, 0, 64, 64}};
    gert::StorageShape gradShape = {{2, 0, 1, 1}, {2, 0, 1, 1}};
    gert::StorageShape argmaxShape = {{2, 0, 1, 1}, {2, 0, 1, 1}};
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_DTYPE: x dtype not float/float16/bf16 (line 126)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_x_dtype)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_INT32;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON: grad shapeSize <= 0 (line 136)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_grad_shapesize_zero)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 0, 1, 1}, {2, 0, 1, 1}};
    gert::StorageShape argmaxShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON: argmax shapeSize <= 0 (line 146)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_argmax_shapesize_zero)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = {{2, 0, 1, 1}, {2, 0, 1, 1}};
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_DTYPE: argmax dtype not int32/int64 (line 155)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_argmax_dtype)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_FLOAT;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON: grad shape != argmax shape (line 161)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_grad_argmax_shape_mismatch)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON: y shape != x shape (line 170)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_y_x_shape_mismatch)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = {{2, 3, 32, 32}, {2, 3, 32, 32}};
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_VALUE_WITH_REASON: data_format not NCHW/NHWC (line 201)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_data_format)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCWH";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_VALUES_WITH_REASON: kernelSize <= 0 (line 211)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_kernel_size_zero)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {0, 0};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_VALUES_WITH_REASON: stride <= 0 (line 221)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_stride_zero)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {0, 0};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_VALUES_WITH_REASON: pad > kernel/2 (line 231)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_pad_exceed_kernel)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {3, 3};
    std::vector<int64_t> strides = {3, 3};
    std::vector<int64_t> pads = {2, 2};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_VALUES_WITH_REASON: dilation <= 0 (line 242)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_invalid_dilation_zero)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{2, 3, 1, 1}, {2, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {0, 0};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

// OP_LOGE_FOR_INVALID_SHAPESIZE: grad shape mismatch with expected (line 85, CheckGradShape)
TEST_F(MaxPoolGradWithArgmaxV3Tiling, tiling_grad_shape_mismatch_expected)
{
    gert::StorageShape xShape = {{2, 3, 64, 64}, {2, 3, 64, 64}};
    gert::StorageShape yShape = xShape;
    gert::StorageShape gradShape = {{5, 3, 1, 1}, {5, 3, 1, 1}};
    gert::StorageShape argmaxShape = gradShape;
    std::vector<int64_t> ksize = {64, 64};
    std::vector<int64_t> strides = {64, 64};
    std::vector<int64_t> pads = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t index_dtype = 3;
    ge::DataType dtype_index = ge::DT_INT32;
    bool ceil_mode = false;
    std::string data_format = "NCHW";
    ExecuteErrorTestCase(xShape, yShape, gradShape, argmaxShape, ksize, strides, pads, dilation, dtype, index_dtype,
                         dtype_index, ceil_mode, data_format);
}

static void ExecuteNchwDilationRegression(int64_t height, int64_t width, int64_t stride, int64_t pad, int64_t dilationH,
                                          int64_t dilationW, bool ceilMode = false)
{
    const int64_t rounding = ceilMode ? stride - 1 : 0;
    const int64_t gradH = (height + 2 * pad - (2 * dilationH + 1) + rounding) / stride + 1;
    const int64_t gradW = (width + 2 * pad - (2 * dilationW + 1) + rounding) / stride + 1;
    gert::StorageShape xShape = {{1, 3, height, width}, {1, 3, height, width}};
    gert::StorageShape gradShape = {{1, 3, gradH, gradW}, {1, 3, gradH, gradW}};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto indexDtype : {ge::DT_INT32, ge::DT_INT64}) {
            SCOPED_TRACE(testing::Message() << "dtype=" << dtype << ", index=" << indexDtype);
            ExecuteTestCase(xShape, xShape, gradShape, gradShape, {3, 3}, {stride, stride}, {pad, pad},
                            {dilationH, dilationW}, dtype, indexDtype == ge::DT_INT32 ? 3 : 9, indexDtype, ceilMode,
                            "NCHW", 101, "", true, ceilMode ? 1 : -1);
        }
    }
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NchwDilationOneBufferCapacity)
{
    ExecuteNchwDilationRegression(33, 35, 1, 1, 1, 1);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NchwDilationTwoBufferCapacity)
{
    ExecuteNchwDilationRegression(33, 35, 1, 1, 2, 2);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NchwDilationThreeBufferCapacity)
{
    ExecuteNchwDilationRegression(39, 65, 2, 0, 3, 3);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NchwAsymmetricDilationBufferCapacity)
{
    ExecuteNchwDilationRegression(39, 65, 2, 0, 1, 3);
    ExecuteNchwDilationRegression(39, 65, 2, 0, 3, 1);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NchwDilatedCeilTailRequiresPadding)
{
    // The final dilated window exceeds the input even though the undilated window fits.
    ExecuteNchwDilationRegression(40, 64, 3, 0, 2, 2, true);
}

static void ExecuteNhwcFallbackCase(int64_t n, int64_t h, int64_t w, int64_t c, int64_t kernel, ge::DataType dtype,
                                    ge::DataType indexDtype, uint64_t expectedKey, int64_t ubSize = 253952,
                                    ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS)
{
    const int64_t gradH = h - kernel + 1;
    const int64_t gradW = w - kernel + 1;
    gert::StorageShape x = {{n, h, w, c}, {n, h, w, c}};
    gert::StorageShape grad = {{n, gradH, gradW, c}, {n, gradH, gradW, c}};
    ExecuteTestCase(x, x, grad, grad, {kernel, kernel}, {1, 1}, {0, 0}, {1, 1}, dtype,
                    indexDtype == ge::DT_INT32 ? 3 : 9, indexDtype, false, "NHWC", expectedKey, "", false, -1, ubSize,
                    expectedStatus);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NhwcUbOverflowUsesSimt)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        ExecuteNhwcFallbackCase(1, 64, 64, 1, 33, dtype, ge::DT_INT64, 910);
    }
    ExecuteNhwcFallbackCase(1, 49, 49, 1, 46, ge::DT_FLOAT, ge::DT_INT32, 910);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NhwcUbBoundaryPreservesVectorRoute)
{
    ExecuteNhwcFallbackCase(1, 49, 49, 1, 44, ge::DT_FLOAT, ge::DT_INT32, 501);
    // Routing follows the platform UB budget, not the chip's nominal capacity.
    ExecuteNhwcFallbackCase(1, 49, 49, 1, 45, ge::DT_FLOAT, ge::DT_INT32, 910);
    ExecuteNhwcFallbackCase(1, 49, 49, 1, 45, ge::DT_FLOAT, ge::DT_INT32, 501, 262144);
    ExecuteNhwcFallbackCase(1, 64, 64, 1, 28, ge::DT_FLOAT16, ge::DT_INT64, 601);
    ExecuteNhwcFallbackCase(1, 64, 64, 1, 29, ge::DT_FLOAT16, ge::DT_INT64, 910);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NhwcFallbackHandlesBatchAndChannels)
{
    ExecuteNhwcFallbackCase(2, 49, 51, 3, 46, ge::DT_FLOAT, ge::DT_INT32, 910);
    ExecuteNhwcFallbackCase(1, 49, 51, 129, 46, ge::DT_FLOAT, ge::DT_INT64, 910);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NhwcFallbackUses64BitGlobalOffsets)
{
    // Per-channel spatial indices still fit int32; the batch offset does not.
    ExecuteNhwcFallbackCase(1000000, 49, 49, 1, 46, ge::DT_FLOAT, ge::DT_INT32, 911);
    ExecuteNhwcFallbackCase(1, 65536, 65536, 1, 46, ge::DT_FLOAT, ge::DT_INT64, 911);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NhwcFallbackUses64BitWindowArithmetic)
{
    gert::StorageShape x = {{2, 3, 5, 3}, {2, 3, 5, 3}};
    gert::StorageShape gradH = {{2, 4, 5, 3}, {2, 4, 5, 3}};
    gert::StorageShape gradW = {{2, 3, 6, 3}, {2, 3, 6, 3}};
    ExecuteTestCase(x, x, gradH, gradH, {2147483648LL, 1}, {1, 1}, {1073741824LL, 0}, {1, 1}, ge::DT_FLOAT, 3,
                    ge::DT_INT32, false, "NHWC", 911, "", false, -1, 262144);
    ExecuteTestCase(x, x, gradW, gradW, {1, 2147483648LL}, {1, 1}, {0, 1073741824LL}, {1, 1}, ge::DT_FLOAT, 3,
                    ge::DT_INT32, false, "NHWC", 911, "", false, -1, 262144);
}

TEST_F(MaxPoolGradWithArgmaxV3Tiling, NhwcSimtRejectsTooSmallUb)
{
    ExecuteNhwcFallbackCase(1, 64, 64, 1, 33, ge::DT_FLOAT, ge::DT_INT64, 910, 128 * 1024, ge::GRAPH_FAILED);
}
