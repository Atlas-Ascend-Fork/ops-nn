/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <gtest/gtest.h>

#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "matmul/quant_batch_matmul_v4/op_host/op_tiling/quant_batch_matmul_v4_compile_info.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling_base.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

namespace {
constexpr uint32_t CORE_COUNT = 16U;

// QuantBatchMatmulV4 tiling-key field layout (quant_batch_matmul_v4_tiling_key.h): TRANS(2bw),
// QUANT_TYPE(4bw), OPTION_ATTRS(2bw), WEIGHTNZ(1bw), SCALEBNZ(1bw), KERNEL_TEMPLATE_TYPE(4bw).
// GET_TPL_TILING_KEY packs each field's INDEX in its ASCENDC_TPL_UINT_DECL list, LSB first
// (AscendC::FastEncodeTilingKeyDirect, template_argument.h). The wrapper passes TRANS=transB,
// QUANT_TYPE=NONE(0), OPTION_ATTRS=NONE(0), WEIGHTNZ=IS_WEIGHT_NZ(1), SCALEBNZ=SCALE_ND(0) and
// kernel types 12/13/14, whose list indexes are 6/7/8 - checked here independently of the macro.
constexpr uint64_t V4_KEY_WEIGHT_NZ = 1UL << 8UL;
constexpr uint64_t V4_KEY_KERNEL_SHIFT = 10UL;
constexpr uint64_t V4_STREAMING_IDX = 6UL; // QBMMV4_X2_PERGROUP(12) index in the KERNEL list
constexpr uint64_t V4_AFULL_IDX = 7UL;     // QBMMV4_X2_PERGROUP_AFULL(13) index
constexpr uint64_t V4_BFULL_IDX = 8UL;     // QBMMV4_X2_PERGROUP_BFULL(14) index

uint64_t ExpectedV4Key(const uint64_t kernelIdx, const bool transB)
{
    return (transB ? 1UL : 0UL) | V4_KEY_WEIGHT_NZ | (kernelIdx << V4_KEY_KERNEL_SHIFT);
}

struct PergroupCase {
    int64_t m = 35;
    int64_t k = 770;
    int64_t n = 80;
    int64_t groupK = 384;
    ge::DataType weightType = ge::DT_INT8;
    bool transB = false;
    bool bias = true;
    ge::DataType biasType = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT16;
    bool requant = false; // y INT8 + FP32[1] y_scale
    bool hasScale = true;
    // GEIR graph construction labels 4-D dense inputs NCHW although their layout is ND.
    ge::Format x1Format = ge::FORMAT_ND;
};

gert::StorageShape MakeShape(const gert::Shape& shape)
{
    gert::StorageShape result;
    result.MutableOriginShape() = shape;
    result.MutableStorageShape() = shape;
    return result;
}

// A non-ND label stands for the GEIR case: 4-D dense activations tagged NCHW.
gert::Shape MakeX1Shape(const PergroupCase& param)
{
    if (param.x1Format != ge::FORMAT_ND) {
        return gert::Shape({1, 1, param.m, param.k});
    }
    return gert::Shape({param.m, param.k});
}

gert::StorageShape MakeWeightShape(const PergroupCase& param)
{
    const int64_t rows = param.transB ? param.n : param.k;
    const int64_t cols = param.transB ? param.k : param.n;
    const int64_t c0 = param.weightType == ge::DT_INT4 ? 64 : 32;
    auto result = MakeShape(gert::Shape({rows, cols}));
    result.MutableStorageShape() = gert::Shape({(cols + c0 - 1) / c0, (rows + 15) / 16, 16, c0});
    return result;
}

void InitPlatform(fe::PlatFormInfos& platform)
{
    platform.Init();
    const char* hardware = R"({"hardware_info": {
        "BT_SIZE": 4096, "load3d_constraints": "0", "Intrinsic_fix_pipe_l0c2out": true,
        "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": true, "Intrinsic_data_move_l12bt": true,
        "Intrinsic_mmad": true, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
        "CORE_NUM": 16, "cube_core_cnt": 16, "vector_core_cnt": 16,
        "core_type_list": "CubeCore,VectorCore", "lut_type": "MTE2_QTABLE"}})";
    std::map<std::string, std::string> soc, spec, intrinsics;
    std::map<std::string, std::string> version = {
        {"SoC_version", "MC62CM12AA"}, {"Short_SoC_version", "MC62CM12AA"}, {"NpuArch", "5102"}};
    GetPlatFormInfos(hardware, soc, spec, intrinsics);
    intrinsics["Intrinsic_mmad"] = "s8s4";
    spec["cube_freq"] = "1800";
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
}

void RunCase(const PergroupCase& param, const uint64_t kernelIdx, const bool success = true)
{
    SCOPED_TRACE(::testing::Message() << "M=" << param.m << " K=" << param.k << " N=" << param.n
                                      << " G=" << param.groupK << " weight=" << param.weightType
                                      << " transB=" << param.transB << " y=" << param.yDtype
                                      << " requant=" << param.requant << " kernelIdx=" << kernelIdx);
    auto x1 = MakeShape(MakeX1Shape(param));
    auto x2 = MakeWeightShape(param);
    const int64_t groups = (param.k + param.groupK - 1) / param.groupK;
    auto scale = MakeShape(gert::Shape({groups, param.n}));
    auto bias = MakeShape(gert::Shape({param.n}));
    auto yScale = MakeShape(gert::Shape({1}));
    auto out = MakeShape(gert::Shape({param.m, param.n}));
    fe::PlatFormInfos platform;
    platform.Init();
    optiling::QuantBatchMatmulV4CompileInfo compileInfo{};
    auto rawTiling = gert::TilingData::CreateCap(4096);
    ASSERT_NE(rawTiling, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(workspaceHolder, nullptr);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    // amct annotates the PG group encoding as [0, 0, G]; the fusion pass writes the plain K group.
    const int64_t groupSize = param.groupK;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(10, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&x1, &x2, param.bias ? &bias : nullptr, nullptr, param.hasScale ? &scale : nullptr,
                                    param.requant ? &yScale : nullptr, nullptr, nullptr, nullptr, nullptr})
                      .OutputShapes({&out})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, ge::DT_INT8, param.x1Format, param.x1Format)
                      .NodeInputTd(1, param.weightType, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, param.biasType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.transB)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)}})
                      .TilingData(rawTiling.get())
                      .Workspace(workspace)
                      .SetOpType("QuantBatchMatmulV4")
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    InitPlatform(*context->GetPlatformInfo());
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantBatchMatmulV4");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    std::string compileJson = "{}";
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({const_cast<char*>(compileJson.c_str()), reinterpret_cast<void*>(&platform)})
                           .Outputs({&compileInfo})
                           .Build();
    auto* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    InitPlatform(*parseContext->GetPlatformInfo());
    ASSERT_EQ(impl->tiling_parse(parseHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    ASSERT_TRUE(compileInfo.supportMmadS8S4);
    ASSERT_EQ(compileInfo.aicNum, CORE_COUNT);
    ASSERT_EQ(compileInfo.aivNum, CORE_COUNT);
    const auto status = impl->tiling(context);
    if (!success) {
        EXPECT_EQ(status, ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), ExpectedV4Key(kernelIdx, param.transB));
    EXPECT_EQ(context->GetBlockDim(), CORE_COUNT);
    ASSERT_EQ(context->GetRawTilingData()->GetDataSize(), sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData));
    DequantBmm::QuantBatchMatmulV3BasicAPITilingData tiling{};
    std::memcpy(&tiling, context->GetRawTilingData()->GetData(), sizeof(tiling));
    EXPECT_EQ(tiling.matmulTiling.m, static_cast<uint32_t>(param.m));
    EXPECT_EQ(tiling.matmulTiling.n, static_cast<uint32_t>(param.n));
    EXPECT_EQ(tiling.matmulTiling.k, static_cast<uint32_t>(param.k));
    EXPECT_EQ(tiling.params.batchA, 1U);
    EXPECT_EQ(tiling.params.batchB, 1U);
    EXPECT_EQ(tiling.params.batchC, 1U);
    EXPECT_EQ(tiling.params.groupSizeK, static_cast<uint32_t>(param.groupK));
    EXPECT_EQ(tiling.params.x2QuantMode, static_cast<uint32_t>(optiling::BasicQuantMode::PERGROUP_MODE));
    if (param.bias) {
        EXPECT_EQ(tiling.params.biasDtype, static_cast<uint32_t>(param.biasType));
    }
}
} // namespace

// The DAV_RESV X2 per-group wrapper re-encodes the shared qbmmv3 load modes (streaming /
// A-resident / B-resident) as QuantBatchMatmulV4 kernel types 12/13/14. The y INT8 requant form
// takes the same route; the y/y_scale linkage is enforced by the v4 checker, not the key.
TEST(QuantBatchMatmulV4X2PerGroupTiling, ChecksAllLoadModesForBothWeightTypesAndTransposes)
{
    for (const auto dtype : {ge::DT_INT8, ge::DT_INT4}) {
        for (const bool transB : {false, true}) {
            PergroupCase param;
            param.weightType = dtype;
            param.transB = transB;
            RunCase(param, V4_STREAMING_IDX);
            param.m = 32;
            param.n = 8192;
            RunCase(param, V4_AFULL_IDX);
            param.m = 8192;
            param.n = 32;
            RunCase(param, V4_BFULL_IDX);
        }
    }
}

TEST(QuantBatchMatmulV4X2PerGroupTiling, RequantInt8OutputWithYScaleUsesThePergroupRoute)
{
    PergroupCase param;
    param.requant = true;
    param.yDtype = ge::DT_INT8;
    RunCase(param, V4_STREAMING_IDX);
}

// D7 twin of the qbmmv3 case: the FP32 bias is consumed by the AIV epilogue and its dtype must
// survive into the tiling data for the kernel's biasIsFp32 switch.
TEST(QuantBatchMatmulV4X2PerGroupTiling, ChecksFp32Bias)
{
    PergroupCase param;
    param.biasType = ge::DT_FLOAT;
    RunCase(param, V4_STREAMING_IDX);
}

// y INT8 <=> y_scale binding of the v4 checker: both mismatch directions must abort the tiling
// instead of silently falling back to the LUT route (the LUT template shares this checker).
TEST(QuantBatchMatmulV4X2PerGroupTiling, RejectsInt8OutputWithoutYScale)
{
    PergroupCase param;
    param.requant = false;
    param.yDtype = ge::DT_INT8;
    RunCase(param, V4_STREAMING_IDX, false);
}

TEST(QuantBatchMatmulV4X2PerGroupTiling, RejectsFp16OutputWithYScale)
{
    PergroupCase param;
    param.requant = true;
    param.yDtype = ge::DT_FLOAT16;
    RunCase(param, V4_STREAMING_IDX, false);
}

// x2_scale is optional on the v4 IR; the wrapper must fail cleanly when it is absent.
TEST(QuantBatchMatmulV4X2PerGroupTiling, RejectsMissingX2Scale)
{
    PergroupCase param;
    param.hasScale = false;
    RunCase(param, V4_STREAMING_IDX, false);
}

TEST(QuantBatchMatmulV4X2PerGroupTiling, RejectsInvalidGroupSizes)
{
    for (const int64_t groupK : {63, 65, 65535}) {
        PergroupCase param;
        param.groupK = groupK;
        RunCase(param, V4_STREAMING_IDX, false);
    }
}

// GEIR graph construction labels 4-D dense activations NCHW although their layout is ND. The shared
// MMAD S8S4 checker must classify every non-FRACTAL_NZ x1 as ND, otherwise the pergroup route aborts
// with "x1 format should be ND" (same regression as the qbmmv3 pergroup UT).
TEST(QuantBatchMatmulV4X2PerGroupTiling, AcceptsNchwLabelledActivation)
{
    PergroupCase param;
    param.x1Format = ge::FORMAT_NCHW;
    RunCase(param, V4_STREAMING_IDX);
}
