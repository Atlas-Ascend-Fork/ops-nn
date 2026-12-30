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
 * \file extend_conv2d.cpp
 * \brief
 */

#define K_MAX_SHAPE_DIM 0
#define CONV_TPL_ASWT_DISABLE

#include "../inc/macro.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && !defined(KERNELUT)
#include "../conv2d_v2/conv2d_v2_common_tilingdata.h"
using Conv2DTilingData = Ops::NN::Conv2dV2::Conv2DTilingData;
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
#include "../conv2d_v2/conv2d_v2_common_tilingdata.h"
using CommonConv2DTilingData = Conv2DTilingData;
#endif
#include "../conv2d_v2/arch35/conv2d_v2.h"
#include "../conv2d_v2/arch35/conv2d_v2_group.h"
#include "../conv2d_v2/arch35/conv2d_v2_tilingkey.h"
#if defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z)
#include "../conv2d_v2/arch35/small_case_opt/full_load/full_load_pipeline.h"
#include "../conv2d_v2/arch35/small_case_opt/cin_split/cin_split_pipeline.h"
#include "../conv2d_v2/arch35/small_case_opt/fm_partload/fm_partload_pipeline.h"
#include "../conv2d_v2/arch35/small_case_opt/weight_partload/weight_partload_pipeline.h"
#elif defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW
// Small-kernel fully-loaded pipeline for the NCHW-weight key (SmallKernel=1),
// used by the A6 aclnn flow where quant_conv2d maps to ExtendConv2D.
#include "../conv2d_v2/arch35/small_case_opt/full_load/full_load_pipeline.h"
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
#include "../conv2d_v2/arch51/conv2d_v2_instr_impl_arch51.h"
#include "../common/arch51/conv_common_func_arch51.h"
#include "../common/arch51/conv_iterate_impl_arch51.h"
#include "../conv2d_v2/arch51/small_case_opt/full_load/full_load_processor_ub_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/weight_partload/weight_partload_processor_ub_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/weight_partload/weight_partload_pipeline_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/fm_partload/fm_partload_pipeline_ub_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/cut_k/cut_k_pipeline_5162.h"
#endif

using namespace AscendC;

#if defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW && \
    defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW
constexpr ConvFormat fmapFormat = ConvFormat::NCHW;
constexpr ConvFormat weightFormat = ConvFormat::NCHW;
constexpr ConvFormat outputFormat = ConvFormat::NCHW;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NHWC && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_HWCN && \
    defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NHWC
constexpr ConvFormat fmapFormat = ConvFormat::NHWC;
constexpr ConvFormat weightFormat = ConvFormat::HWCN;
constexpr ConvFormat outputFormat = ConvFormat::NHWC;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_FRACTAL_Z && \
    defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW
constexpr ConvFormat fmapFormat = ConvFormat::NCHW;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z;
constexpr ConvFormat outputFormat = ConvFormat::NCHW;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NHWC && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_FRACTAL_Z && \
    defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NHWC
constexpr ConvFormat fmapFormat = ConvFormat::NHWC;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z;
constexpr ConvFormat outputFormat = ConvFormat::NHWC;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && \
    FORMAT_FILTER == FORMAT_FRACTAL_Z_C04 && defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW
constexpr ConvFormat fmapFormat = ConvFormat::NCHW;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z_C04;
constexpr ConvFormat outputFormat = ConvFormat::NCHW;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NHWC && defined(FORMAT_FILTER) && \
    FORMAT_FILTER == FORMAT_FRACTAL_Z_C04 && defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NHWC
constexpr ConvFormat fmapFormat = ConvFormat::NHWC;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z_C04;
constexpr ConvFormat outputFormat = ConvFormat::NHWC;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_FRACTAL_Z && \
    defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NHWC
constexpr ConvFormat fmapFormat = ConvFormat::NCHW;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z;
constexpr ConvFormat outputFormat = ConvFormat::NHWC;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NHWC && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_FRACTAL_Z && \
    defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW
constexpr ConvFormat fmapFormat = ConvFormat::NHWC;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z;
constexpr ConvFormat outputFormat = ConvFormat::NCHW;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && \
    FORMAT_FILTER == FORMAT_FRACTAL_Z_C04 && defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NHWC
constexpr ConvFormat fmapFormat = ConvFormat::NCHW;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z_C04;
constexpr ConvFormat outputFormat = ConvFormat::NHWC;
#elif defined(FORMAT_X) && FORMAT_X == FORMAT_NHWC && defined(FORMAT_FILTER) && \
    FORMAT_FILTER == FORMAT_FRACTAL_Z_C04 && defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW
constexpr ConvFormat fmapFormat = ConvFormat::NHWC;
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z_C04;
constexpr ConvFormat outputFormat = ConvFormat::NCHW;
#endif
constexpr ConvFormat biasFormat = ConvFormat::ND;
constexpr ConvFormat scaleFormat = ConvFormat::ND;

template <int8_t FmapTiling, int8_t WeightTiling, int8_t L1PingPong, int8_t L0PingPong, int8_t OutputOrder,
          int8_t GroupType, int8_t EnableSmallChannel, int8_t WeightUbTrans, int8_t FmapCopyMode, int8_t InnerBatch,
          int8_t BatchOne, int8_t NoPad, int8_t SmallWeight, int8_t SmallKernel, int8_t IsASWT, int8_t ConvToL1 = 0>
__global__ __aicore__ void extend_conv2d(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR scale0,
                                         GM_ADDR relu_weight0, GM_ADDR clip_value0, GM_ADDR scale1,
                                         GM_ADDR relu_weight1, GM_ADDR clip_value1, GM_ADDR y0, GM_ADDR y1,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && !defined(KERNELUT)
    REGISTER_TILING_DEFAULT(Ops::NN::Conv2dV2::Conv2DTilingData);
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
    GET_TILING_DATA_WITH_STRUCT(CommonConv2DTilingData, tilingData, tiling);
#else
    GET_TILING_DATA(tilingData, tiling);
#endif

#if defined(DTYPE_X) && defined(DTYPE_FILTER) && defined(DTYPE_Y0)

    using fmapType = ConvType<TPosition::GM, fmapFormat, DTYPE_X>;
    using weightType = ConvType<TPosition::GM, weightFormat, DTYPE_FILTER>;
    using outputType = ConvType<TPosition::GM, outputFormat, DTYPE_Y0>;
#if defined(DTYPE_BIAS)
    using biasType = ConvType<TPosition::GM, biasFormat, DTYPE_BIAS>;
#else
    using biasType = ConvType<TPosition::GM, biasFormat, half>; // only for compile
#endif
    using scaleType = ConvType<TPosition::GM, scaleFormat, uint64_t>;
#if defined(DTYPE_Y1)
    using output1Type = DTYPE_Y1;
#else
    using output1Type = half; // only for compile
#endif
#if defined(DTYPE_CLIP_VALUE0)
    using clipValue0Type = DTYPE_CLIP_VALUE0;
#else
    using clipValue0Type = float;
#endif

    SetSysWorkspace(workspace);
    GM_ADDR user = GetUserWorkspace(workspace);

    ExtendParams extendParams(scale0, relu_weight0, clip_value0, scale1, relu_weight1, clip_value1, y1);

#if defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z)
    // Small-kernel pipelines (FRACTAL_Z/NZ weight only). The guard matches the include
    // guard above: only these builds can instantiate the keys, so other formats skip the
    // whole dispatch chain and fall through to the base/group kernel below.
    constexpr bool l0bFullLoad = (SmallWeight == CONV_WEIGHT_SMALLER_THAN_BL0);
    if constexpr (SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
        constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
        // Single-batch splitting keeps the original ExtendConv2D template: the UB weight_partload path has a
        // precision issue on the last N tile of M0 that affects output channels. The base template only admits
        // singleCoreBatch == 1, so multi-batch splitting must stay on the UB template with A1_BATCH_FREE handshakes.
        if (tilingData.singleCoreBatch == 1U) {
            small_conv_5162::WeightPartloadPipeline5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type,
                                                        isNHWCin, isNHWCout, weightFormat, Conv2DTilingData>
                op;
            op(tilingData, x, filter, bias, y0, &extendParams);
        } else {
            small_conv_5162_ub::WeightPartloadPipelineUb5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type,
                                                             isNHWCin, isNHWCout, weightFormat, CommonConv2DTilingData>
                op;
            op(tilingData, x, filter, bias, y0, &extendParams);
        }
#else
        if constexpr (weightFormat == ConvFormat::FRACTAL_Z) {
            constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
            constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
            constexpr bool isHw = (OutputOrder == static_cast<int8_t>(ConvOutputOrder::HW_MODE));
            constexpr bool oneBatch = (BatchOne == CONV_ONE_BATCH);
            // FmapLoadMode: SPLIT when kAL1 < full K or the block window cannot stay
            // A1-resident (hoL1/woL1 below the core's range — the tiling's streaming
            // decision); FULL otherwise. FULL sizes its A1 as the whole block window,
            // so routing a non-resident window there overflows the A1 reservation.
            const uint32_t GK0Fmap = C0_SIZE / sizeof(DTYPE_X);
            const uint32_t cinFullFmap = AlignB(static_cast<uint32_t>(tilingData.singleCoreCi), GK0Fmap);
            const uint32_t fullKFmap = cinFullFmap * static_cast<uint32_t>(tilingData.kernelHxkernelW);
            const bool blockWindowResident = isHw ? (tilingData.singleCoreHo <= tilingData.hoL1 &&
                                                     tilingData.singleCoreWo <= tilingData.woL1) :
                                                    (tilingData.singleCoreHo <= tilingData.hoL1);
            const bool fmChunked = static_cast<uint32_t>(tilingData.kAL1) < fullKFmap || !blockWindowResident;
            if (fmChunked) {
                small_conv::WeightPartloadPipeline<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin,
                                                   isNHWCout, ConvFormat::FRACTAL_Z, isHw,
                                                   small_conv::FmapLoadMode::SPLIT, oneBatch, Conv2DTilingData,
                                                   InnerBatch>
                    op;
                op(tilingData, x, filter, bias, y0, &extendParams);
            } else {
                small_conv::WeightPartloadPipeline<
                    DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin, isNHWCout,
                    ConvFormat::FRACTAL_Z, isHw, small_conv::FmapLoadMode::FULL, oneBatch, Conv2DTilingData, InnerBatch>
                    op;
                op(tilingData, x, filter, bias, y0, &extendParams);
            }
        }
#endif
    } else if constexpr (SmallKernel == CONV_SMALL_KERNEL_FM_PARTLOAD) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // fm_partload of this chip.
        constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
        constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
        small_conv_5162_ub::FmPartloadPipelineUb5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type,
                                                     isNHWCin, isNHWCout, weightFormat, CommonConv2DTilingData>
            op;
        op(tilingData, x, filter, bias, y0, &extendParams);
#else
        constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
        constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
        constexpr bool isHw = (OutputOrder == static_cast<int8_t>(ConvOutputOrder::HW_MODE));
        constexpr bool oneBatch = (BatchOne == CONV_ONE_BATCH);
        small_conv::FmPartloadPipeline<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin, isNHWCout,
                                       ConvFormat::FRACTAL_Z, isHw, oneBatch, Conv2DTilingData, InnerBatch, l0bFullLoad>
            op;
        op(tilingData, x, filter, bias, y0, &extendParams);
#endif
    } else if constexpr (SmallKernel == CONV_SMALL_KERNEL && weightFormat == ConvFormat::FRACTAL_Z) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        if constexpr (ConvToL1 == CONV_TO_L1_ENABLE_TILING_KH) {
            constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
            constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
            small_conv_5162_ub::CutKPipeline5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin,
                                                 isNHWCout, weightFormat, CommonConv2DTilingData>()(
                tilingData, x, filter, bias, y0, &extendParams);
        } else {
            // UB fusion template of this chip: it also writes the second output and the swish LUT activation.
            constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
            constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
            small_conv_5162_ub::FullLoadPipelineUb5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type,
                                                       isNHWCin, isNHWCout, weightFormat, CommonConv2DTilingData>
                op;
            op(tilingData, x, filter, bias, y0, &extendParams);
        }
#else
        constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
        constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
        constexpr bool isHw = (OutputOrder == static_cast<int8_t>(ConvOutputOrder::HW_MODE));
        // The tiling-key InnerBatch SEL template parameter goes straight into
        // the pipeline (ConvInnerBatch definitions). Innerbatch only routes to
        // the base class (FullLoadProcessor); the dispatch's isParallelism gate
        // below keeps CinSplit/FmPartload on SINGLE maps.
        constexpr bool oneBatch = (BatchOne == CONV_ONE_BATCH);

        const static uint32_t GK0 = C0_SIZE / sizeof(DTYPE_FILTER);
        uint32_t cinAligned = AlignB(tilingData.singleCoreCi, GK0);
        bool isParallelism = false;
        if constexpr (!isHw) {                // The current L1 splitting is not suitable for the HW mode.
            if (tilingData.innerBatch == 1) { // innerbatch only goes through the base class
                if (tilingData.kernelHxkernelW == 1 && cinAligned >= 2 * 2 * GK0) {
                    isParallelism = true;
                } else if (tilingData.kernelHxkernelW != 1 && cinAligned >= 2 * GK0) {
                    isParallelism = true;
                }
            }
        }

        if (isParallelism) {
            small_conv::CinSplitPipeline<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin, isNHWCout,
                                         ConvFormat::FRACTAL_Z, isHw, oneBatch, Conv2DTilingData, l0bFullLoad>
                op;
            op(tilingData, x, filter, bias, y0, &extendParams);
        } else {
            small_conv::FullLoadPipeline<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin, isNHWCout,
                                         ConvFormat::FRACTAL_Z, isHw, InnerBatch, Conv2DTilingData, l0bFullLoad>
                op;
            op(tilingData, x, filter, bias, y0, &extendParams);
        }
#endif
    } else
#endif
#if defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW
        // NCHW-weight small-kernel fully-loaded pipeline (SmallKernel=1): fmap and
        // weight are both L1-resident, M-mode. Used by the A6 aclnn flow where
        // quant_conv2d maps to ExtendConv2D; the scale (VDEQ) reaches the pipeline
        // via ExtendParams (SetupGmTool reads ep->scale0).
        if constexpr (SmallKernel == CONV_SMALL_KERNEL) {
            constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
            constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
            constexpr bool isHw = (OutputOrder == static_cast<int8_t>(ConvOutputOrder::HW_MODE));
            constexpr bool oneBatch = (BatchOne == CONV_ONE_BATCH);
            constexpr bool l0bFullLoad = (SmallWeight == CONV_WEIGHT_SMALLER_THAN_BL0);
            small_conv::FullLoadPipeline<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y0, output1Type, isNHWCin, isNHWCout,
                                         weightFormat, isHw, InnerBatch, Conv2DTilingData, l0bFullLoad>
                op;
            op(tilingData, x, filter, bias, y0, &extendParams);
        } else
#endif
        {
            if constexpr (GroupType == CONV_GROUP_TYPE_NORMAL_CONV) {
                Conv2dBase<fmapType, weightType, outputType, biasType, scaleType,
                           Conv2DV1Param<FmapTiling, WeightTiling, L1PingPong, L0PingPong, OutputOrder, GroupType,
                                         EnableSmallChannel, WeightUbTrans, FmapCopyMode, InnerBatch, BatchOne, NoPad,
                                         SmallWeight, IsExtendConv2D::TRUE, output1Type, 0, ConvToL1, clipValue0Type>>
                    baseConv2d;
                baseConv2d.RunConv2dKernel(x, filter, bias, y0, tilingData, &extendParams, user);
            } else {
                GroupConv2d<fmapType, weightType, outputType, biasType, scaleType,
                            Conv2DV1Param<FmapTiling, WeightTiling, L1PingPong, L0PingPong, OutputOrder, GroupType,
                                          EnableSmallChannel, WeightUbTrans, FmapCopyMode, InnerBatch, BatchOne, NoPad,
                                          SmallWeight, IsExtendConv2D::TRUE, output1Type, 0, ConvToL1, clipValue0Type>>
                    groupConv2d;
                groupConv2d.RunConv2dKernel(x, filter, bias, y0, tilingData, &extendParams);
            }
        }

#endif
}
