/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_v2_arch35_checks_extra_tiling.cpp
 * \brief Additional white-box UT for conv3d_v2 arch35 base tiling checks (input/attrs/limits/base/tilingkey).
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "log/log.h"
#include "array_ops.h"
#include "tests/ut/common/ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "test_cube_util.h"
#include "tests/ut/common/kernel_run_context_facker.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch35/conv3d_v2_base_tiling.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch35/conv3d_v2_base_tiling_template_tilingkey.h"

using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling::conv_ops_tiling;

namespace {
constexpr uint64_t NUM_4 = 4;

gert::StorageShape MakeShape(const std::vector<int64_t>& origin, const std::vector<int64_t>& storage)
{
    gert::StorageShape s;
    s.MutableOriginShape().SetDimNum(origin.size());
    s.MutableStorageShape().SetDimNum(storage.size());
    for (size_t i = 0; i < origin.size(); ++i) {
        s.MutableOriginShape().SetDim(i, origin[i]);
    }
    for (size_t i = 0; i < storage.size(); ++i) {
        s.MutableStorageShape().SetDim(i, storage[i]);
    }
    return s;
}

struct CtxOpts {
    std::string opType = "Conv3DV2";
    std::vector<int64_t> fmap = {1, 16, 8, 16, 16};
    std::vector<int64_t> weightOrigin = {16, 16, 1, 1, 1};
    std::vector<int64_t> weightStorage; // empty => same as origin
    bool hasBias = true;
    std::vector<int64_t> bias = {16};
    bool hasScale = false;
    std::vector<int64_t> scale = {16};
    std::vector<int64_t> output = {1, 16, 8, 16, 16};
    ge::DataType fmapDtype = DT_FLOAT16;
    ge::DataType weightDtype = DT_FLOAT16;
    ge::DataType biasDtype = DT_FLOAT16;
    ge::DataType scaleDtype = DT_FLOAT;
    ge::DataType outDtype = DT_FLOAT16;
    ge::Format fmapFormat = FORMAT_NCDHW;
    ge::Format weightOriginFormat = FORMAT_NCDHW;
    ge::Format weightStorageFormat = FORMAT_NCDHW;
    ge::Format biasFormat = FORMAT_ND;
    ge::Format scaleFormat = FORMAT_ND;
    ge::Format outFormat = FORMAT_NCDHW;
    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    int64_t groups = 1;
    std::string dataFormat = "NCDHW";
    int64_t offsetX = 0;
    std::string padMode = "SPECIFIC";
    std::string roundMode = "rint";
};

const char* const kCompileInfo = R"({"hardware_info":
    {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
    "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
    "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
    "BT_SIZE": 4096, "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
    "core_type_list": "CubeCore,VectorCore"}})";

} // namespace

class Conv3dArch35ExtraTest : public testing::Test {
protected:
    void SetUp() override { platformInfo_.Init(); }

    gert::KernelRunContextHolder BuildCtx(const CtxOpts& o, size_t tilingCap = 4096)
    {
        std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
        GetPlatFormInfos(kCompileInfo, soc_infos, aicore_spec, intrinsics);
        aicore_spec.insert({"fb0_size", "4096"});
        std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

        auto wss = o.weightStorage.empty() ? o.weightOrigin : o.weightStorage;
        gert::StorageShape fmap = MakeShape(o.fmap, o.fmap);
        gert::StorageShape weight = MakeShape(o.weightOrigin, wss);
        gert::StorageShape bias = MakeShape(o.bias, o.bias);
        gert::StorageShape scale = MakeShape(o.scale, o.scale);
        gert::StorageShape output = MakeShape(o.output, o.output);

        std::vector<void*> inputShapes = {&fmap, &weight, o.hasBias ? &bias : nullptr, o.hasScale ? &scale : nullptr};
        std::vector<void*> outputShapes = {&output};

        tilingData_ = gert::TilingData::CreateCap(tilingCap);
        wsHolder_ = gert::ContinuousVector::Create<size_t>(4096);
        auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder_.get());
        EXPECT_NE(tilingData_, nullptr);
        EXPECT_NE(wsHolder_, nullptr);

        std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
        if (o.opType == "QuantConv3D") {
            attrs.emplace_back("quant_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(0));
            attrs.emplace_back("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.strides));
            attrs.emplace_back("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.pads));
            attrs.emplace_back("dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.dilations));
            attrs.emplace_back("groups", Ops::NN::AnyValue::CreateFrom<int64_t>(o.groups));
            attrs.emplace_back("data_format", Ops::NN::AnyValue::CreateFrom<std::string>(o.dataFormat));
            attrs.emplace_back("offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(o.offsetX));
            attrs.emplace_back("round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(o.roundMode));
            attrs.emplace_back("pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>(o.padMode));
        } else {
            attrs.emplace_back("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.strides));
            attrs.emplace_back("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.pads));
            attrs.emplace_back("dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.dilations));
            attrs.emplace_back("groups", Ops::NN::AnyValue::CreateFrom<int64_t>(o.groups));
            attrs.emplace_back("data_format", Ops::NN::AnyValue::CreateFrom<std::string>(o.dataFormat));
            attrs.emplace_back("offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(o.offsetX));
            attrs.emplace_back("pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>(o.padMode));
            attrs.emplace_back("enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false));
        }

        auto holder = gert::TilingContextFaker()
                          .SetOpType(o.opType)
                          .NodeIoNum(NUM_4, 1)
                          .IrInstanceNum({1, 1, 1, 1})
                          .InputShapes(inputShapes)
                          .OutputShapes(outputShapes)
                          .CompileInfo(&compileInfo_)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo_))
                          .NodeInputTd(0, o.fmapDtype, o.fmapFormat, o.fmapFormat)
                          .NodeInputTd(1, o.weightDtype, o.weightOriginFormat, o.weightStorageFormat)
                          .NodeInputTd(2, o.biasDtype, o.biasFormat, o.biasFormat)
                          .NodeInputTd(3, o.scaleDtype, o.scaleFormat, o.scaleFormat)
                          .NodeOutputTd(0, o.outDtype, o.outFormat, o.outFormat)
                          .NodeAttrs(attrs)
                          .TilingData(tilingData_.get())
                          .Workspace(ws)
                          .Build();

        gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
        EXPECT_NE(ctx, nullptr);
        EXPECT_NE(ctx->GetPlatformInfo(), nullptr);
        ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
        ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        return holder;
    }

    static void InitCommonFields(Conv3dBaseTilingV2& sut)
    {
        sut.paramInfo_.nodeType = "Conv3DV2";
        sut.descInfo_.fMapDtype = DT_FLOAT16;
        sut.descInfo_.weightDtype = DT_FLOAT16;
        sut.descInfo_.biasDtype = DT_FLOAT16;
        sut.descInfo_.outDtype = DT_FLOAT16;
        sut.descInfo_.scaleDtype = DT_FLOAT;
        sut.descInfo_.fMapFormat = FORMAT_NCDHW;
        sut.descInfo_.weightFormat = FORMAT_NCDHW;
        sut.descInfo_.outFormat = FORMAT_NCDHW;
        sut.descInfo_.biasFormat = FORMAT_ND;
        sut.descInfo_.scaleFormat = FORMAT_ND;
        sut.oriShapeAttrInfo_.oriFmapN = 1;
        sut.oriShapeAttrInfo_.oriFmapC = 16;
        sut.oriShapeAttrInfo_.oriFmapD = 8;
        sut.oriShapeAttrInfo_.oriFmapH = 16;
        sut.oriShapeAttrInfo_.oriFmapW = 16;
        sut.oriShapeAttrInfo_.oriWeightN = 16;
        sut.oriShapeAttrInfo_.oriWeightC = 16;
        sut.oriShapeAttrInfo_.oriWeightD = 1;
        sut.oriShapeAttrInfo_.oriWeightH = 1;
        sut.oriShapeAttrInfo_.oriWeightW = 1;
        sut.oriShapeAttrInfo_.oriOutputN = 1;
        sut.oriShapeAttrInfo_.oriOutputC = 16;
        sut.oriShapeAttrInfo_.oriOutputD = 8;
        sut.oriShapeAttrInfo_.oriOutputH = 16;
        sut.oriShapeAttrInfo_.oriOutputW = 16;
    }

protected:
    optiling::conv_ops_tiling::ConvTilingParseInfo compileInfo_;
    fe::PlatFormInfos platformInfo_;
    std::unique_ptr<uint8_t[]> tilingData_;
    std::unique_ptr<uint8_t[]> wsHolder_;
};

// ============================================================================
// conv3d_v2_base_tiling_check_input.cpp
// ============================================================================

TEST_F(Conv3dArch35ExtraTest, parse_fmap_shape_dim4_fail)
{
    CtxOpts o;
    o.fmap = {1, 16, 8, 16};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.ParseFmapShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_weight_shape_dim4_fail)
{
    CtxOpts o;
    o.weightOrigin = {16, 16, 1, 1};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.ParseWeightShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_fmap_shape_invalid_dims_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);

    sut.oriShapeAttrInfo_.oriFmapN = 0;
    EXPECT_EQ(sut.CheckFmapShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriFmapN = 1;
    sut.oriShapeAttrInfo_.oriFmapC = 0;
    EXPECT_EQ(sut.CheckFmapShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriFmapC = 16;
    sut.oriShapeAttrInfo_.oriFmapD = 0;
    EXPECT_EQ(sut.CheckFmapShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriFmapD = 8;
    sut.oriShapeAttrInfo_.oriFmapH = 0;
    EXPECT_EQ(sut.CheckFmapShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriFmapH = 16;
    sut.oriShapeAttrInfo_.oriFmapW = 0;
    EXPECT_EQ(sut.CheckFmapShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_weight_shape_invalid_dims_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);

    sut.oriShapeAttrInfo_.oriWeightD = 0;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriWeightD = 1000000;
    sut.oriShapeAttrInfo_.oriWeightH = 1000000;
    sut.oriShapeAttrInfo_.oriWeightW = 1;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriWeightD = 1;
    sut.oriShapeAttrInfo_.oriWeightH = 0;
    sut.oriShapeAttrInfo_.oriWeightW = 1;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriWeightH = 1;
    sut.oriShapeAttrInfo_.oriWeightW = 0;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriWeightW = 1;
    sut.oriShapeAttrInfo_.oriWeightN = 0;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_weight_shape_nz_mismatch_fail)
{
    CtxOpts o;
    o.weightOrigin = {16, 16, 1, 1, 1};
    o.weightStorage = {1, 1, 16, 8};
    o.weightStorageFormat = FORMAT_FRACTAL_Z_3D;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.descInfo_.weightFormat = FORMAT_FRACTAL_Z_3D;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_bias_shape_dequant_without_bias_fail)
{
    CtxOpts o;
    o.hasBias = false;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = true;
    sut.flagInfo_.hasBias = false;
    EXPECT_EQ(sut.ParseBiasShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_bias_shape_wrong_dim_fail)
{
    CtxOpts o;
    o.bias = {16, 1};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.hasBias = true;
    EXPECT_EQ(sut.ParseBiasShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_bias_shape_c_mismatch_fail)
{
    CtxOpts o;
    o.bias = {1, 8, 1, 1, 1};
    o.biasFormat = FORMAT_NCDHW;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.hasBias = true;
    sut.paramInfo_.paramsFormat = {FORMAT_NCDHW, FORMAT_NCDHW, FORMAT_NCDHW};
    GetConvParamsIdx(sut.paramInfo_.paramsFormat, sut.paramInfo_.paramsIdxVec);
    EXPECT_EQ(sut.ParseBiasShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_bias_shape_non_c_dim_not_one_fail)
{
    CtxOpts o;
    o.bias = {1, 16, 2, 1, 1};
    o.biasFormat = FORMAT_NCDHW;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.hasBias = true;
    sut.paramInfo_.paramsFormat = {FORMAT_NCDHW, FORMAT_NCDHW, FORMAT_NCDHW};
    GetConvParamsIdx(sut.paramInfo_.paramsFormat, sut.paramInfo_.paramsIdxVec);
    EXPECT_EQ(sut.ParseBiasShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_output_shape_invalid_dims_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);

    sut.oriShapeAttrInfo_.oriOutputD = 0;
    EXPECT_EQ(sut.CheckOutputShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriOutputD = 8;
    sut.oriShapeAttrInfo_.oriOutputH = 0;
    EXPECT_EQ(sut.CheckOutputShape(), ge::GRAPH_FAILED);
    sut.oriShapeAttrInfo_.oriOutputH = 16;
    sut.oriShapeAttrInfo_.oriOutputW = 0;
    EXPECT_EQ(sut.CheckOutputShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_input_desc_dequant_bad_format_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = true;
    sut.descInfo_.outFormat = FORMAT_NCDHW; // dequant requires NDHWC output
    EXPECT_EQ(sut.CheckInputDesc(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_input_desc_unsupported_format_combo_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = false;
    sut.descInfo_.weightFormat = FORMAT_FRACTAL_Z_3D;
    sut.paramInfo_.paramsFormat = {FORMAT_NCDHW, FORMAT_FRACTAL_Z_3D, FORMAT_NCDHW};
    sut.convBase_.ConvBaseInit(sut.shapeInfo_, sut.descInfo_, sut.flagInfo_, sut.paramInfo_, ctx);
    EXPECT_EQ(sut.CheckInputDesc(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_quant_scale_dtype_branches)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);

    sut.flagInfo_.quantFlag = true;
    sut.descInfo_.scaleDtype = DT_FLOAT;
    EXPECT_EQ(sut.CheckQuantScaleDtype(), ge::GRAPH_FAILED);

    sut.flagInfo_.quantFlag = false;
    sut.flagInfo_.isConv3dDequant = true;
    sut.descInfo_.scaleDtype = DT_FLOAT16;
    EXPECT_EQ(sut.CheckQuantScaleDtype(), ge::GRAPH_FAILED);

    sut.descInfo_.scaleDtype = DT_FLOAT;
    EXPECT_EQ(sut.CheckQuantScaleDtype(), ge::GRAPH_SUCCESS);
}

TEST_F(Conv3dArch35ExtraTest, check_quant_scale_desc_bad_format_fail)
{
    CtxOpts o;
    o.hasScale = true;
    o.scale = {16};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = true;
    sut.flagInfo_.hasScale = true;
    sut.descInfo_.scaleFormat = FORMAT_NCDHW;
    EXPECT_EQ(sut.CheckQuantScaleDesc(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_quant_scale_desc_bad_dim_fail)
{
    CtxOpts o;
    o.hasScale = true;
    o.scale = {16, 1};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = true;
    sut.flagInfo_.hasScale = true;
    sut.descInfo_.scaleFormat = FORMAT_ND;
    EXPECT_EQ(sut.CheckQuantScaleDesc(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_quant_scale_desc_size_mismatch_fail)
{
    CtxOpts o;
    o.hasScale = true;
    o.scale = {8};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = true;
    sut.flagInfo_.hasScale = true;
    sut.descInfo_.scaleFormat = FORMAT_ND;
    sut.oriShapeAttrInfo_.oriWeightN = 16;
    EXPECT_EQ(sut.CheckQuantScaleDesc(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_params_dtype_invalid_branches_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);

    // with bias: invalid combination
    sut.flagInfo_.hasBias = true;
    sut.flagInfo_.quantFlag = false;
    sut.descInfo_.fMapDtype = DT_FLOAT16;
    sut.descInfo_.weightDtype = DT_FLOAT16;
    sut.descInfo_.biasDtype = DT_FLOAT;
    sut.descInfo_.outDtype = DT_FLOAT16;
    EXPECT_EQ(sut.CheckParamsDtype(), ge::GRAPH_FAILED);

    // without bias: invalid combination
    sut.flagInfo_.hasBias = false;
    sut.descInfo_.outDtype = DT_FLOAT;
    EXPECT_EQ(sut.CheckParamsDtype(), ge::GRAPH_FAILED);
}

// ============================================================================
// conv3d_v2_base_tiling_check_attrs.cpp
// ============================================================================

TEST_F(Conv3dArch35ExtraTest, parse_stride_legal_wrong_list_size_fail)
{
    CtxOpts o;
    o.strides = {1, 1, 1, 1};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.ParseStrideLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_ori_attr_shape_stride_d_out_of_range_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.oriShapeAttrInfo_.oriStrideD = 1000001;
    EXPECT_EQ(sut.CheckOriAttrShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_dilation_legal_wrong_list_size_fail)
{
    CtxOpts o;
    o.dilations = {1, 1, 1, 1};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.ParseDilationLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_ori_dilation_shape_d_out_of_range_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.oriShapeAttrInfo_.oriDilationD = 1000001;
    EXPECT_EQ(sut.CheckOriDilationShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, get_ori_pad_from_attr_pad_wrong_size_fail)
{
    CtxOpts o;
    o.pads = {0, 0, 0, 0, 0};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.GetOriPadFromAttrPad(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_ori_pad_legal_d_out_of_range_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.oriShapeAttrInfo_.oriPadHead = 1000001;
    EXPECT_EQ(sut.CheckOriPadLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_group_legal_dequant_groups_not_one_fail)
{
    CtxOpts o;
    o.groups = 2;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.isConv3dDequant = true;
    sut.flagInfo_.quantFlag = false;
    EXPECT_EQ(sut.ParseGroupLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_group_legal_auto_derive_groups)
{
    CtxOpts o;
    o.fmap = {1, 32, 8, 16, 16};
    o.weightOrigin = {16, 16, 1, 1, 1};
    o.groups = 1;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.oriShapeAttrInfo_.oriFmapC = 32;
    sut.oriShapeAttrInfo_.oriWeightC = 16;
    sut.oriShapeAttrInfo_.oriGroups = 1;
    sut.flagInfo_.isConv3dDequant = false;
    EXPECT_EQ(sut.ParseGroupLegal(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut.oriShapeAttrInfo_.oriGroups, 2);
}

TEST_F(Conv3dArch35ExtraTest, parse_group_legal_ndhwc_group_allowed)
{
    // Upstream removed the NDHWC-weight + groups>1 restriction; groups is accepted here and the
    // unsupported format combination is rejected later by the format check.
    CtxOpts o;
    o.groups = 2;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.apiInputPlatformInfo_.npuArch = Ops::Base::DAV_9201;
    sut.descInfo_.weightFormat = FORMAT_NDHWC;
    sut.oriShapeAttrInfo_.oriFmapC = 16;
    sut.oriShapeAttrInfo_.oriWeightC = 16;
    sut.oriShapeAttrInfo_.oriGroups = 2;
    sut.flagInfo_.isConv3dDequant = false;
    EXPECT_EQ(sut.ParseGroupLegal(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut.attrInfo_.groups, 2U);
}

TEST_F(Conv3dArch35ExtraTest, parse_quant_data_format_legal_invalid_fail)
{
    CtxOpts o;
    o.opType = "QuantConv3D";
    o.dataFormat = "NDHWC";
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.ParseQuantDataFormatLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_quant_offset_x_hif8_nonzero_fail)
{
    CtxOpts o;
    o.opType = "QuantConv3D";
    o.fmapDtype = DT_HIFLOAT8;
    o.offsetX = 1;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.ParseQuantOffsetXLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_quant_offset_x_out_of_range_fail)
{
    CtxOpts o;
    o.opType = "QuantConv3D";
    o.offsetX = 128;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.ParseQuantOffsetXLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_quant_round_mode_int8_bad_fail)
{
    CtxOpts o;
    o.opType = "QuantConv3D";
    o.outDtype = DT_INT8;
    o.roundMode = "round";
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.ParseQuantRoundModeLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, parse_quant_round_mode_hif8_bad_fail)
{
    CtxOpts o;
    o.opType = "QuantConv3D";
    o.outDtype = DT_HIFLOAT8;
    o.roundMode = "rint";
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.ParseQuantRoundModeLegal(), ge::GRAPH_FAILED);
}

// ============================================================================
// conv3d_v2_base_tiling_check_limits.cpp
// ============================================================================

TEST_F(Conv3dArch35ExtraTest, check_load3d_stride_overflow_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.attrInfo_.strideH = 64;
    EXPECT_EQ(sut.CheckLoad3DStride(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_load3d_dilation_overflow_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.attrInfo_.dilationH = 256;
    EXPECT_EQ(sut.CheckLoad3DDialtion(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_load3d_pad_overflow_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.attrInfo_.padTop = 256;
    EXPECT_EQ(sut.CheckLoad3DPad(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_load3d_weight_posk_overflow_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.shapeInfo_.kh = 256;
    sut.shapeInfo_.kw = 256;
    sut.descInfo_.fMapDtype = DT_FLOAT16;
    EXPECT_EQ(sut.CheckLoad3DWeight(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, check_datacopy_ndhwc_weight_not_limited)
{
    // Upstream removed the NDHWC weight DataCopy limit; only NCDHW fmap is constrained now.
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.descInfo_.fMapFormat = FORMAT_NDHWC;
    sut.descInfo_.weightFormat = FORMAT_NDHWC;
    sut.shapeInfo_.kh = 1;
    sut.shapeInfo_.kw = 1;
    sut.shapeInfo_.kd = 1;
    sut.shapeInfo_.ci = 65536;
    EXPECT_EQ(sut.CheckDataCopyLimits(), ge::GRAPH_SUCCESS);
}

// ============================================================================
// conv3d_v2_base_tiling.cpp / fast_tiling.cpp
// ============================================================================

TEST_F(Conv3dArch35ExtraTest, get_groups_info_ori_group_conv)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.attrInfo_.groups = 2;
    sut.shapeInfo_.ci = 2;
    sut.shapeInfo_.co = 2;
    sut.shapeInfo_.kd = 1;
    sut.shapeInfo_.kh = 1;
    sut.shapeInfo_.kw = 1;
    sut.descInfo_.weightDtype = DT_INT8;
    sut.flagInfo_.isKernelSplit = false;
    sut.apiInputPlatformInfo_.ubSize = 1024;
    EXPECT_EQ(sut.GetGroupsInfo(), ConvGroupType::ORI_GROUP_CONV);
}

TEST_F(Conv3dArch35ExtraTest, get_shape_attrs_info_bad_params_idx_fail)
{
    CtxOpts o;
    o.hasBias = true;
    o.hasScale = true;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.paramInfo_.paramsIdxVec[0].resize(1);
    EXPECT_EQ(sut.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, prepare_tiling_check_fmap_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.paramInfo_.paramsFormat = {FORMAT_NCDHW, FORMAT_NCDHW, FORMAT_NCDHW};
    GetConvParamsIdx(sut.paramInfo_.paramsFormat, sut.paramInfo_.paramsIdxVec);
    sut.convBase_.ConvBaseInit(sut.shapeInfo_, sut.descInfo_, sut.flagInfo_, sut.paramInfo_, ctx);
    sut.oriShapeAttrInfo_.oriFmapN = 0;
    EXPECT_EQ(sut.PrepareTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, post_tiling_small_buffer_fail)
{
    auto holder = BuildCtx(CtxOpts{}, 8);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, post_tiling_weight_ub_trans_sets_blockdim)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.tilingKeyPara_.weightUbTrans = WEIGHT_UB_TRANS_OPEN;
    sut.opInfo_->aicoreNum = 32;
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetBlockDim(), 32U);
}

// ============================================================================
// conv3d_v2_base_tiling_template_tilingkey.cpp
// ============================================================================

namespace optiling {
namespace conv_ops_tiling {
uint64_t CeilDiv(uint64_t a, uint64_t b);
uint32_t AlignB(uint32_t a, uint32_t b);
} // namespace conv_ops_tiling
} // namespace optiling

TEST_F(Conv3dArch35ExtraTest, tilingkey_ceildiv_alignb_zero_divisor)
{
    EXPECT_EQ(optiling::conv_ops_tiling::CeilDiv(10, 0), 0U);
    EXPECT_EQ(optiling::conv_ops_tiling::AlignB(10, 0), 0U);
}

TEST_F(Conv3dArch35ExtraTest, tilingkey_mmode_only_m_full_load)
{
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    ConvAscendcTilingFlag flagInfo;
    ConvAscendcDescInfo descInfo;
    ConvAscendcShapesInfo shapeInfo;
    NumBlocksRes numBlocksRes;
    ConvOpsConstParams params;
    tilingData.singleCoreHo = 1;
    tilingData.hoL1 = 2;
    tilingData.hoL0 = 2;
    Conv3dV2BaseTilingKey key(tilingData, flagInfo, descInfo, shapeInfo, numBlocksRes, params);
    EXPECT_EQ(key.GetFmpTilingValMMode(false), ONLY_M_FULLLOAD_AL1_AL0);
}

TEST_F(Conv3dArch35ExtraTest, tilingkey_hwmode_only_m_full_load_and_special_cond)
{
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    ConvAscendcTilingFlag flagInfo;
    ConvAscendcDescInfo descInfo;
    ConvAscendcShapesInfo shapeInfo;
    NumBlocksRes numBlocksRes;
    ConvOpsConstParams params;
    params.m0 = 16;
    tilingData.singleCoreHo = 1;
    tilingData.hoL1 = 2;
    tilingData.hoL0 = 2;
    tilingData.singleCoreWo = 1;
    tilingData.woL1 = 2;
    tilingData.woL0 = 2;
    Conv3dV2BaseTilingKey key(tilingData, flagInfo, descInfo, shapeInfo, numBlocksRes, params);
    EXPECT_EQ(key.GetFmpTilingValHWMode(false), ONLY_M_FULLLOAD_AL1_AL0);

    // Special woL1 full-load exclusion condition
    tilingData.singleCoreWo = 3;
    tilingData.woL1 = 4;
    tilingData.woL0 = 2;
    tilingData.hoL0 = 2;
    Conv3dV2BaseTilingKey key2(tilingData, flagInfo, descInfo, shapeInfo, numBlocksRes, params);
    EXPECT_EQ(key2.GetFmpTilingValHWMode(false), FMP_OTHER);
}

TEST_F(Conv3dArch35ExtraTest, tilingkey_weight_ub_trans_open)
{
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    tilingData.bUbNStep = 1;
    tilingData.bUbKStep = 1;
    ConvAscendcTilingFlag flagInfo;
    ConvAscendcDescInfo descInfo;
    ConvAscendcShapesInfo shapeInfo;
    NumBlocksRes numBlocksRes;
    ConvOpsConstParams params;
    Conv3dV2BaseTilingKey key(tilingData, flagInfo, descInfo, shapeInfo, numBlocksRes, params);
    EXPECT_EQ(key.GetWeightUbTransVal(), WEIGHT_UB_TRANS_OPEN);
}

TEST_F(Conv3dArch35ExtraTest, tilingkey_reset_para_branches)
{
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    ConvAscendcTilingFlag flagInfo;
    ConvAscendcDescInfo descInfo;
    ConvAscendcShapesInfo shapeInfo;
    NumBlocksRes numBlocksRes;
    ConvOpsConstParams params;
    Conv3dV2BaseTilingKey key(tilingData, flagInfo, descInfo, shapeInfo, numBlocksRes, params);

    ConvTilingKeyPara para;
    para.weightTiling = 1;
    para.fmpTiling = 0;
    para.outputOrder = 0;
    key.ReSetTilingKeyPara(para);
    EXPECT_EQ(para.weightTiling, WEIGHT_OTHER);

    ConvTilingKeyPara para2;
    para2.weightTiling = 0;
    para2.fmpTiling = 1;
    para2.outputOrder = 0;
    key.ReSetTilingKeyPara(para2);
    EXPECT_EQ(para2.fmpTiling, FMP_OTHER);
}

// ============================================================================
// Round 3: reachable C-class lines (fast_tiling BBmode / api_tiling / check_input)
// ============================================================================

namespace {

void InitArch35ApiTestBase(Conv3dBaseTilingV2& sut)
{
    Conv3dArch35ExtraTest::InitCommonFields(sut);
    sut.attrInfo_.groups = 1;
    sut.attrInfo_.strideH = 1;
    sut.attrInfo_.strideW = 1;
    sut.attrInfo_.strideD = 1;
    sut.attrInfo_.dilationH = 1;
    sut.attrInfo_.dilationW = 1;
    sut.attrInfo_.dilationD = 1;
    sut.shapeInfo_.batch = 1;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.co = 16;
    sut.shapeInfo_.di = 4;
    sut.shapeInfo_.hi = 16;
    sut.shapeInfo_.wi = 16;
    sut.shapeInfo_.kd = 3;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.dout = 2;
    sut.shapeInfo_.ho = 14;
    sut.shapeInfo_.wo = 14;
    sut.convOpsConstParams_.m0 = 16;
    sut.convOpsConstParams_.n0 = 16;
    sut.convOpsConstParams_.k0 = 16;
    sut.convOpsConstParams_.ci1 = 1;
    sut.convOpsConstParams_.co1 = 1;
    sut.numBlocksRes.batchDim = 1;
    sut.numBlocksRes.mDim = 1;
    sut.numBlocksRes.nDim = 1;
    sut.numBlocksRes.doDim = 1;
    sut.numBlocksRes.hoDim = 1;
    sut.numBlocksRes.groupDim = 1;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.mBasicBlockFlag = false;
    sut.flagInfo_.quantFlag = false;
    sut.flagInfo_.hasBias = false;
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    EXPECT_EQ(sut.ApiTilingGetPlatformInfo(), ge::GRAPH_SUCCESS);
    sut.opInfo_->aicoreNum = 32;
    sut.opInfo_->l1Size = 524288;
    sut.opInfo_->l0aSize = 65536;
    sut.opInfo_->l0bSize = 65536;
    sut.opInfo_->l0cSize = 262144;
    sut.opInfo_->ubSize = 262144;
    sut.opInfo_->btSize = 4096;
    sut.apiInputPlatformInfo_.npuArch = Ops::Base::DAV_9201;
    sut.apiInputPlatformInfo_.aicoreNum = 32;
    sut.apiInputPlatformInfo_.l1Size = 524288;
    sut.apiInputPlatformInfo_.l0ASize = 65536;
    sut.apiInputPlatformInfo_.l0BSize = 65536;
    sut.apiInputPlatformInfo_.l0CSize = 262144;
    sut.apiInputPlatformInfo_.ubSize = 262144;
    sut.apiInputPlatformInfo_.btSize = 4096;
    sut.conv3dApiTiling_.platformInfo.npuArch = Ops::Base::DAV_9201;
    sut.conv3dApiTiling_.platformInfo.aicoreNum = 32;
    sut.conv3dApiTiling_.platformInfo.l1Size = 524288;
    sut.conv3dApiTiling_.platformInfo.l0ASize = 65536;
    sut.conv3dApiTiling_.platformInfo.l0BSize = 65536;
    sut.conv3dApiTiling_.platformInfo.l0CSize = 262144;
    sut.conv3dApiTiling_.platformInfo.ubSize = 262144;
    sut.conv3dApiTiling_.platformInfo.btSize = 4096;
    sut.InitApiTilingCommon();
}

} // namespace

TEST_F(Conv3dArch35ExtraTest, parse_output_shape_dim4_fail)
{
    CtxOpts o;
    o.output = {1, 16, 14, 14};
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    EXPECT_EQ(sut.ParseOutputShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, numblocks_decision_msplit_basic_block)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitCommonFields(sut);
    sut.attrInfo_.groups = 1;
    sut.attrInfo_.strideH = 1;
    sut.attrInfo_.strideW = 1;
    sut.attrInfo_.strideD = 1;
    sut.attrInfo_.dilationH = 1;
    sut.attrInfo_.dilationW = 1;
    sut.attrInfo_.dilationD = 1;
    // Enough work per basic block (batch*dout=64 > aicoreNum=32) so SelectMModeAlgorithm accepts BBmode.
    sut.shapeInfo_.batch = 4;
    sut.shapeInfo_.dout = 16;
    sut.shapeInfo_.ho = 8;
    sut.shapeInfo_.wo = 8;
    sut.shapeInfo_.hi = 8;
    sut.shapeInfo_.wi = 8;
    sut.shapeInfo_.di = 16;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.co = 16;
    sut.shapeInfo_.kd = 3;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.convOpsConstParams_.m0 = 16;
    sut.convOpsConstParams_.n0 = 16;
    sut.convOpsConstParams_.k0 = 16;
    sut.convOpsConstParams_.ci1 = 1;
    sut.convOpsConstParams_.co1 = 1;
    sut.flagInfo_.mSplitModeFlag = true;
    // quantFlag makes W5HD-9201 TryPlan reject the shape so the M-split basic-block path is used.
    sut.flagInfo_.quantFlag = true;
    sut.flagInfo_.hasBias = false;
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    EXPECT_EQ(sut.ApiTilingGetPlatformInfo(), ge::GRAPH_SUCCESS);
    sut.opInfo_->aicoreNum = 32;
    sut.opInfo_->l1Size = 524288;
    sut.opInfo_->l0aSize = 65536;
    sut.opInfo_->l0bSize = 65536;
    sut.opInfo_->l0cSize = 262144;
    sut.opInfo_->ubSize = 262144;
    sut.opInfo_->btSize = 4096;
    sut.apiInputPlatformInfo_.npuArch = Ops::Base::DAV_9201;
    sut.apiInputPlatformInfo_.aicoreNum = 32;
    sut.apiInputPlatformInfo_.l1Size = 524288;
    sut.apiInputPlatformInfo_.l0ASize = 65536;
    sut.apiInputPlatformInfo_.l0BSize = 65536;
    sut.apiInputPlatformInfo_.l0CSize = 262144;
    sut.apiInputPlatformInfo_.ubSize = 262144;
    sut.apiInputPlatformInfo_.btSize = 4096;
    sut.conv3dApiTiling_.platformInfo.npuArch = Ops::Base::DAV_9201;
    sut.conv3dApiTiling_.platformInfo.aicoreNum = 32;
    sut.conv3dApiTiling_.platformInfo.l1Size = 524288;
    sut.conv3dApiTiling_.platformInfo.l0ASize = 65536;
    sut.conv3dApiTiling_.platformInfo.l0BSize = 65536;
    sut.conv3dApiTiling_.platformInfo.l0CSize = 262144;
    sut.conv3dApiTiling_.platformInfo.ubSize = 262144;
    sut.conv3dApiTiling_.platformInfo.btSize = 4096;

    sut.NumBlocksDecision();

    EXPECT_TRUE(sut.flagInfo_.mBasicBlockFlag);
    EXPECT_GT(sut.numBlocksRes.batchDim, 0U);
    EXPECT_GT(sut.numBlocksRes.mDim, 0U);
    EXPECT_GT(sut.numBlocksRes.nDim, 0U);
    EXPECT_GT(sut.numBlocksRes.doDim, 0U);
    EXPECT_GT(sut.numBlocksRes.groupDim, 0U);
}

TEST_F(Conv3dArch35ExtraTest, get_conv3d_api_tiling_bbmode_zero_block_info_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitArch35ApiTestBase(sut);
    sut.flagInfo_.mBasicBlockFlag = true;
    sut.conv3dBasicBlockInfo_ = conv_tiling::BasicBlockInfo{};

    // The BBmode dispatch logs its block info and then fails on the zeroed basic-block parameters.
    EXPECT_EQ(sut.GetConv3dApiTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dArch35ExtraTest, get_conv3d_api_tiling_w5hd_plan_check_res_fail)
{
    auto holder = BuildCtx(CtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv3dBaseTilingV2 sut(ctx);
    InitArch35ApiTestBase(sut);
    // hf32Mode == 1 exercises Conv3dOpTilingSetShape's SetHF32 branch.
    sut.attrInfo_.hf32Mode = 1;
    // Pretend the W5HD-9201 planner already produced the tiling: Compute() is skipped and
    // CheckTilingRes() rejects the untouched tiling result (mAL1 == 0).
    sut.useW5hdPlan9201_ = true;
    sut.flagInfo_.mBasicBlockFlag = false;

    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    EXPECT_EQ(sut.GetConv3dApiTiling(), ge::GRAPH_FAILED);
}
