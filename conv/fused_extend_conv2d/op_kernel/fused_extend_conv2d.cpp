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
 * \file fused_extend_conv2d.cpp
 */

#define K_MAX_SHAPE_DIM 0

#include "../inc/macro.h"
#include <type_traits>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
#include "../conv2d_v2/conv2d_v2_common_tilingdata.h"
using Conv2DTilingData = Ops::NN::Conv2dV2::Conv2DTilingData;
#endif
#include "../conv2d_v2/arch35/conv2d_v2.h"
#include "../conv2d_v2/arch35/conv2d_v2_tilingkey.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
#include "../conv2d_v2/arch51/small_case_opt/full_load/full_load_processor_ub_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/weight_partload/weight_partload_processor_ub_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/fm_partload/fm_partload_pipeline_ub_5162.h"
#include "../conv2d_v2/arch51/small_case_opt/cut_k/cut_k_pipeline_5162.h"
#endif

using namespace AscendC;

#if defined(FORMAT_X) && FORMAT_X == FORMAT_NHWC
constexpr ConvFormat fmapFormat = ConvFormat::NHWC;
#else
constexpr ConvFormat fmapFormat = ConvFormat::NCHW;
#endif
#if defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_HWCN
constexpr ConvFormat weightFormat = ConvFormat::HWCN;
#elif defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW
constexpr ConvFormat weightFormat = ConvFormat::NCHW;
#else
constexpr ConvFormat weightFormat = ConvFormat::FRACTAL_Z;
#endif
constexpr ConvFormat outputFormat = fmapFormat;
constexpr ConvFormat biasFormat = ConvFormat::ND;
constexpr ConvFormat scaleFormat = ConvFormat::ND;

template <int8_t FmapTiling, int8_t WeightTiling, int8_t L1PingPong, int8_t L0PingPong, int8_t OutputOrder,
          int8_t GroupType, int8_t EnableSmallChannel, int8_t WeightUbTrans, int8_t FmapCopyMode, int8_t InnerBatch,
          int8_t BatchOne, int8_t NoPad, int8_t SmallWeight, int8_t SmallKernel, int8_t IsASWT, int8_t ConvToL1 = 0>
__global__ __aicore__ void fused_extend_conv2d(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR x2, GM_ADDR relu_weight,
                                               GM_ADDR relu_value, GM_ADDR scale_deq, GM_ADDR scale_req,
                                               GM_ADDR offset_req, GM_ADDR y, GM_ADDR y_req, GM_ADDR workspace,
                                               GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

#if defined(DTYPE_X) && defined(DTYPE_FILTER) && defined(DTYPE_Y)

#if defined(DTYPE_BIAS)
    using biasType = ConvType<TPosition::GM, biasFormat, DTYPE_BIAS>;
#else
    using biasType = ConvType<TPosition::GM, biasFormat, half>; // only for compile
#endif
#if defined(DTYPE_Y_REQ)
    using output1Type = DTYPE_Y_REQ;
#else
    using output1Type = half; // only for compile
#endif

    SetSysWorkspace(workspace);

    ExtendParams extendParams;
    extendParams.InitFusedV2(x2, relu_weight, relu_value, scale_deq, scale_req, offset_req, y_req);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162) && defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z)
    constexpr bool isNHWCin = (fmapFormat == ConvFormat::NHWC);
    constexpr bool isNHWCout = (outputFormat == ConvFormat::NHWC);
    if constexpr (SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
        small_conv_5162_ub::WeightPartloadPipelineUb5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y, output1Type,
                                                         isNHWCin, isNHWCout, weightFormat,
                                                         std::remove_const_t<decltype(tilingData)>, true>
            op;
        op(tilingData, x, filter, bias, y, &extendParams);
    } else if constexpr (SmallKernel == CONV_SMALL_KERNEL_FM_PARTLOAD) {
        small_conv_5162_ub::FmPartloadPipelineUb5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y, output1Type, isNHWCin,
                                                     isNHWCout, weightFormat, std::remove_const_t<decltype(tilingData)>,
                                                     true>
            op;
        op(tilingData, x, filter, bias, y, &extendParams);
    } else if constexpr (SmallKernel == CONV_SMALL_KERNEL && ConvToL1 == CONV_TO_L1_ENABLE_TILING_KH) {
        small_conv_5162_ub::CutKPipeline5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y, output1Type, isNHWCin,
                                             isNHWCout, weightFormat, std::remove_const_t<decltype(tilingData)>, true>
            op;
        op(tilingData, x, filter, bias, y, &extendParams);
    } else if constexpr (SmallKernel == CONV_SMALL_KERNEL) {
        small_conv_5162_ub::FullLoadPipelineUb5162<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y, output1Type, isNHWCin,
                                                   isNHWCout, weightFormat, std::remove_const_t<decltype(tilingData)>,
                                                   true>
            op;
        op(tilingData, x, filter, bias, y, &extendParams);
    }
#endif

#endif
}
