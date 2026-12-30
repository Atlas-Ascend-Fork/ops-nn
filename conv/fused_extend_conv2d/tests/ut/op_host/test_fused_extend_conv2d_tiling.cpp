/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base.h"
#include "../../../../conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.h"
#include "../../../op_host/op_tiling/arch51/fused_extend_conv2d_tiling_impl.h"
#include "../../../op_host/op_tiling/arch51/fused_extend_conv2d_tilingdata.h"

using namespace ge;

namespace {
// Tiling cases use literal tensor shapes, descriptors and expected quant modes.
// NOLINTBEGIN(readability-magic-numbers)
// Conv2dBaseTiling derives opInfo_ from the shared Conv2dTilingCache. Earlier ExtendConv2D tiling tests in the same
// process leave a different SoC version cached, so force platform discovery from this test context and restore the
// previous cache state afterwards to keep the suite order-independent.
class ScopedFusedTilingSocCache {
public:
    ScopedFusedTilingSocCache()
        : cache_(optiling::conv_ops_tiling::Conv2dTilingCache::GetInstance()),
          savedArch_(cache_.GetSocVersion()),
          savedInfo_(cache_.GetPlatFormInfo())
    {
        cache_.SetSocVersion(NpuArch::DAV_RESV, optiling::conv_ops_tiling::ConvTilingParseInfo());
    }

    ~ScopedFusedTilingSocCache() { cache_.SetSocVersion(savedArch_, savedInfo_); }

private:
    optiling::conv_ops_tiling::Conv2dTilingCache& cache_;
    NpuArch savedArch_;
    optiling::conv_ops_tiling::ConvTilingParseInfo savedInfo_;
};

struct FusedTilingOptions {
    std::string fuseType = "add";
    std::string actType = "none";
    bool hasBias = true;
    // Tail AscendQuant was folded: Fused input7 scale_req and input8 offset_req are present and y is INT8.
    bool tailQuantized = false;
    // INT8 x/filter with head scale_deq only (dequant-only, no tail requantization).
    bool int8DequantOnly = false;
    // Conv per-tensor quant: scale_deq is [1] instead of the default per-channel [cout].
    bool perTensorScaleDeq = false;
    std::vector<int64_t> featureShape = {1, 16, 16, 16};
    std::vector<int64_t> weightShape = {16, 16, 3, 3};
    std::vector<int64_t> pads = {1, 1, 1, 1};
};

void RunFusedTiling(const FusedTilingOptions& options, ge::graphStatus& status, uint64_t& key,
                    uint8_t* quantMode0 = nullptr)
{
    ScopedFusedTilingSocCache socCacheGuard;
    const std::string opType = "FusedExtendConv2D";
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    const int64_t batch = options.featureShape[0];
    const int64_t cin = options.featureShape[1];
    const int64_t hi = options.featureShape[2];
    const int64_t wi = options.featureShape[3];
    const int64_t cout = options.weightShape[0];
    const int64_t kh = options.weightShape[2];
    const int64_t kw = options.weightShape[3];
    const int64_t ho = hi + options.pads[0] + options.pads[1] - kh + 1;
    const int64_t wo = wi + options.pads[2] + options.pads[3] - kw + 1;

    gert::StorageShape fmap = {{batch, cin, hi, wi}, {batch, cin, hi, wi}};
    gert::StorageShape weight = {{cout, cin, kh, kw}, {cout, cin, kh, kw}};
    gert::StorageShape bias = {{cout}, {cout}};
    gert::StorageShape x2 = {{batch, cout, ho, wo}, {batch, cout, ho, wo}};
    const int64_t deqScaleLen = options.perTensorScaleDeq ? 1 : cout;
    gert::StorageShape deqScale = {{deqScaleLen}, {deqScaleLen}};
    gert::StorageShape reqScale = {{1}, {1}};
    gert::StorageShape reqOffset = {{1}, {1}};
    gert::StorageShape output0 = {{batch, cout, ho, wo}, {batch, cout, ho, wo}};
    gert::StorageShape output1 = {{batch, cout, ho, wo}, {batch, cout, ho, wo}};
    std::vector<void*> inputShapes = {&fmap,
                                      &weight,
                                      options.hasBias ? &bias : nullptr,
                                      &x2,
                                      nullptr,
                                      nullptr,
                                      options.int8DequantOnly ? &deqScale : nullptr,
                                      options.tailQuantized ? &reqScale : nullptr,
                                      options.tailQuantized ? &reqOffset : nullptr};
    std::vector<void*> outputShapes = {&output0, &output1};
    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = options.pads;
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    std::vector<uint32_t> irNums = {1, 1, 1, 1, 1, 1, 1, 1, 1};

    std::string compileInfoString = R"({"hardware_info":
      {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
       "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
       "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
       "BT_SIZE": 4096, "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
       "core_type_list": "CubeCore,VectorCore"}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    std::map<std::string, std::string> socVersionInfos = {{"NpuArch", "5162"}};
    aicoreSpec.insert({"fb0_size", "4096"});
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::conv_ops_tiling::ConvTilingParseInfo compileInfo;
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs(
                               {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                           .Outputs({&compileInfo})
                           .Build();
    auto* parseCtx = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parseCtx->GetPlatformInfo()->Init());
    parseCtx->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseCtx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(opImpl->tiling_parse(parseHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    const ge::DataType fmapDtype = options.int8DequantOnly ? DT_INT8 : DT_FLOAT16;
    const ge::DataType weightDtype = options.int8DequantOnly ? DT_INT8 : DT_FLOAT16;
    const ge::DataType biasDtype = options.int8DequantOnly ? DT_INT32 : DT_FLOAT16;
    const ge::DataType outputDtype = options.tailQuantized ? DT_INT8 : DT_FLOAT16;
    const int64_t dtypeAttr = static_cast<int64_t>(outputDtype);
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(9, 2)
                      .IrInstanceNum(irNums)
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, fmapDtype, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeInputTd(1, weightDtype, FORMAT_NCHW, FORMAT_FRACTAL_Z)
                      .NodeInputTd(2, biasDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(3, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(4, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(5, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(6, DT_INT64, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(7, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(8, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeOutputTd(1, outputDtype, FORMAT_NCHW, FORMAT_NCHW)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
                                  {"op_impl_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtypeAttr)},
                                  {"y_req_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtypeAttr)},
                                  {"act_type", Ops::NN::AnyValue::CreateFrom<std::string>(options.actType)},
                                  {"fuse_type", Ops::NN::AnyValue::CreateFrom<std::string>(options.fuseType)},
                                  {"ascendc_op_para_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"fixed_shift_value", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"total_shape", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({})}})
                      .TilingData(tilingData.get())
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    status = opImpl->tiling(ctx);
    key = status == ge::GRAPH_SUCCESS ? ctx->GetTilingKey() : 0;
    if (quantMode0 != nullptr && status == ge::GRAPH_SUCCESS) {
        optiling::FusedExtendConv2DTilingData tiling(ctx->GetRawTilingData()->GetData());
        *quantMode0 = tiling.get_quantMode0();
    }
}

TEST(FusedExtendConv2DHostTilingTest, rejects_fp16_add_without_quantization)
{
    FusedTilingOptions options;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t key = 0;
    RunFusedTiling(options, status, key);
    EXPECT_NE(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 0U);
}

TEST(FusedExtendConv2DHostTilingTest, rejects_fp16_silu_add_relu_without_quantization)
{
    FusedTilingOptions options;
    options.fuseType = "add_relu";
    options.actType = "silu";
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t key = 0;
    RunFusedTiling(options, status, key);
    EXPECT_NE(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 0U);
}

TEST(FusedExtendConv2DHostTilingTest, rejects_large_channel_nonquantized_target_shape)
{
    FusedTilingOptions options;
    options.featureShape = {1, 512, 14, 14};
    options.weightShape = {1024, 512, 1, 1};
    options.pads = {0, 0, 0, 0};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t key = 0;
    RunFusedTiling(options, status, key);
    EXPECT_NE(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 0U);
}

TEST(FusedExtendConv2DHostTilingTest, accepts_quantized_tail_fp16_silu_add_relu)
{
    FusedTilingOptions options;
    options.fuseType = "add_relu";
    options.actType = "silu";
    options.tailQuantized = true;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t key = 0;
    uint8_t quantMode0 = 0xff;
    RunFusedTiling(options, status, key, &quantMode0);
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_NE(key, 0U);
    EXPECT_EQ(quantMode0, static_cast<uint8_t>(optiling::conv_ops_tiling::QuantMode::NO_QUANT));
}

TEST(FusedExtendConv2DHostTilingTest, accepts_int8_dequant_only_without_tail_requant)
{
    FusedTilingOptions options;
    options.int8DequantOnly = true;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t key = 0;
    uint8_t quantMode0 = 0xff;
    RunFusedTiling(options, status, key, &quantMode0);
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_NE(key, 0U);
    EXPECT_EQ(quantMode0, static_cast<uint8_t>(optiling::conv_ops_tiling::QuantMode::VECTOR_QUANT));
}

TEST(FusedExtendConv2DHostTilingTest, accepts_int8_dequant_only_per_tensor_scale_deq)
{
    FusedTilingOptions options;
    options.int8DequantOnly = true;
    options.perTensorScaleDeq = true;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t key = 0;
    uint8_t quantMode0 = 0xff;
    RunFusedTiling(options, status, key, &quantMode0);
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_NE(key, 0U);
    EXPECT_EQ(quantMode0, static_cast<uint8_t>(optiling::conv_ops_tiling::QuantMode::SCALAR_QUANT));
}
// NOLINTEND(readability-magic-numbers)
} // namespace
