/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "avg_pool_v2_aicpu.h"
#include "aicpu/nn_aicpu_register.h"

#include <cmath>
#include <string>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* SAvgPoolV2 = "AvgPoolV2";
constexpr int DimSize = 4;
constexpr int InputNum = 1;
constexpr int OutputNum = 1;
constexpr int IndexBatch = 0;
constexpr int IndexChannel = 1;
constexpr int IndexHeight = 2;
constexpr int IndexWeight = 3;
constexpr int64_t kMaxDivisorOverride = 255;

struct CalcAttr {
    int64_t input_h;
    int64_t input_w;
    int64_t k_size_h;
    int64_t k_size_w;
    int64_t strides_h;
    int64_t strides_w;
    int64_t pad_h_top;
    int64_t pad_h_bottom;
    int64_t pad_w_left;
    int64_t pad_w_right;
};

struct CalcAttrWithOut {
    int64_t input_h;
    int64_t input_w;
    int64_t k_size_h;
    int64_t k_size_w;
    int64_t strides_h;
    int64_t strides_w;
    int64_t pad_h_top;
    int64_t pad_h_bottom;
    int64_t pad_w_left;
    int64_t pad_w_right;
    int64_t divisorOverride;
    int64_t output_h;
    int64_t output_w;
};

struct CalcSum {
    int64_t hstart;
    int64_t hend;
    int64_t wstart;
    int64_t wend;
    int64_t input_w;
    int64_t pool_size;
};

} // namespace

namespace aicpu {
uint32_t AvgPoolV2CpuKernel::CheckParam(CpuKernelContext& ctx)
{
    Tensor* input_tensor = ctx.Input(0);
    auto input_shape = input_tensor->GetTensorShape();
    std::vector<int64_t> dims = input_shape->GetDimSizes();
    KERNEL_CHECK_FALSE((dims.size() == DimSize), KERNEL_STATUS_PARAM_INVALID, "%s dims size [%zu] must = 4.",
                       SAvgPoolV2, dims.size());
    AttrValue* k_size_ptr = ctx.GetAttr("ksize");
    KERNEL_CHECK_NULLPTR(k_size_ptr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr ksize fail.", SAvgPoolV2);
    std::vector<int64_t> ksize = k_size_ptr->GetListInt();
    KERNEL_CHECK_FALSE((ksize.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                       "%s kernel_size [%ld] must be a tuple of four ints.", SAvgPoolV2, ksize.size());
    KERNEL_CHECK_FALSE((ksize[IndexBatch] == 1), KERNEL_STATUS_PARAM_INVALID, "%s kernel size batch [%ld] must be 1.",
                       SAvgPoolV2, ksize[IndexBatch]);
    AttrValue* strides_ptr = ctx.GetAttr("strides");
    KERNEL_CHECK_NULLPTR(strides_ptr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr strides fail.", SAvgPoolV2);
    std::vector<int64_t> strides = strides_ptr->GetListInt();
    KERNEL_CHECK_FALSE((strides.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                       "%s strides [%ld] must be a tuple of four ints.", SAvgPoolV2, strides.size());
    KERNEL_CHECK_FALSE((strides[IndexBatch] == 1), KERNEL_STATUS_PARAM_INVALID,
                       "%s strides size batch [%ld] must be 1.", SAvgPoolV2, strides[IndexBatch]);
    AttrValue* pads_ptr = ctx.GetAttr("pads");
    if (pads_ptr != nullptr) {
        std::vector<int64_t> pads = pads_ptr->GetListInt();
        KERNEL_CHECK_FALSE((pads.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                           "%s pads [%ld] must be a tuple of four ints.", SAvgPoolV2, pads.size());
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
static void CalSum(struct CalcSum cal, const T* ptr_input, T* ptr_output, int64_t spatialStride)
{
    int64_t hstart, hend, wstart, wend, input_w;
    int64_t pool_size;
    hstart = cal.hstart;
    hend = cal.hend;
    wstart = cal.wstart;
    wend = cal.wend;
    input_w = cal.input_w;
    pool_size = cal.pool_size;
    T sum = static_cast<T>(0);
    int64_t kx, ky;
    for (ky = hstart; ky < hend; ++ky) {
        for (kx = wstart; kx < wend; ++kx) {
            sum += ptr_input[(ky * input_w + kx) * spatialStride];
        }
    }
    *ptr_output += sum / static_cast<T>(pool_size);
}

template <typename T>
static void DoCompute(T* ptr_output, const T* ptr_input, struct CalcAttrWithOut getAttr, bool exclusive,
                      int64_t spatialStride)
{
    int64_t input_h = getAttr.input_h, input_w = getAttr.input_w, k_size_h = getAttr.k_size_h,
            k_size_w = getAttr.k_size_w, strides_h = getAttr.strides_h, strides_w = getAttr.strides_w,
            pad_h_top = getAttr.pad_h_top, pad_w_left = getAttr.pad_w_left, output_h = getAttr.output_h,
            output_w = getAttr.output_w;
    for (int64_t i = 0; i < output_h * output_w; ++i) {
        ptr_output[i * spatialStride] = static_cast<T>(0);
    }
    for (int64_t yy = 0; yy < output_h; ++yy) {
        for (int64_t xx = 0; xx < output_w; ++xx) {
            int64_t hstart = yy * strides_h - pad_h_top;
            int64_t wstart = xx * strides_w - pad_w_left;
            int64_t hend = std::min(hstart + k_size_h, input_h + getAttr.pad_h_bottom);
            int64_t wend = std::min(wstart + k_size_w, input_w + getAttr.pad_w_right);
            int64_t pool_size = (hend - hstart) * (wend - wstart);
            hstart = std::max(hstart, static_cast<int64_t>(0));
            wstart = std::max(wstart, static_cast<int64_t>(0));
            hend = std::min(hend, input_h);
            wend = std::min(wend, input_w);
            if (hstart >= hend || wstart >= wend) {
                continue;
            }
            if (exclusive) {
                pool_size = (hend - hstart) * (wend - wstart);
            }
            if (getAttr.divisorOverride != 0) {
                pool_size = getAttr.divisorOverride;
            }
            struct CalcSum cal = {hstart, hend, wstart, wend, input_w, pool_size};
            if (pool_size != 0) {
                auto* element = ptr_output + (yy * output_w + xx) * spatialStride;
                CalSum<T>(cal, ptr_input, element, spatialStride);
            }
        }
    }
}

template <typename T>
static uint32_t CalBatchChannel(CpuKernelContext& ctx, const int64_t& batch, int64_t& channels,
                                struct CalcAttrWithOut getAttr, bool exclusive, bool channelsLast)
{
    const Tensor& input = *(ctx.Input(0));
    int64_t input_h = getAttr.input_h, input_w = getAttr.input_w, output_h = getAttr.output_h,
            output_w = getAttr.output_w;
    Tensor& output = *(ctx.Output(0));
    T* input_data = static_cast<T*>(input.GetData());
    T* output_data = static_cast<T*>(output.GetData());
    if (batch == 0 || channels == 0 || output_h == 0 || output_w == 0) {
        return KERNEL_STATUS_OK;
    }
    uint32_t cores = CpuKernelUtils::GetCPUNum(ctx);
    const auto shards = std::min(std::max(int64_t{1}, static_cast<int64_t>(cores) - 2), channels);
    if (shards == 0) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto per_unit_size = channels / shards;
    const auto spatialStride = channelsLast ? channels : 1;
    auto pool_compute = [&](int64_t start, int64_t end) {
        for (auto k = start; k < end; ++k) {
            for (int64_t p = 0; p < batch; ++p) {
                const auto outputOffset = p * channels * output_h * output_w +
                                          (channelsLast ? k : k * output_h * output_w);
                const auto inputOffset = p * channels * input_h * input_w + (channelsLast ? k : k * input_h * input_w);
                DoCompute<T>(output_data + outputOffset, input_data + inputOffset, getAttr, exclusive, spatialStride);
            }
        }
    };
    return CpuKernelUtils::ParallelFor(ctx, channels, per_unit_size, pool_compute);
}

static int64_t GetOutputDim(int64_t input, int64_t window, int64_t stride, int64_t padBefore, int64_t padAfter,
                            bool ceilMode, bool calculated)
{
    if (stride == 0) {
        return -1;
    }
    const auto extent = input - window + padBefore + padAfter;
    // Match VALID InferShape when a negative extent would truncate toward zero.
    if (!calculated && !ceilMode) {
        return (extent + stride) / stride;
    }
    const auto numerator = extent + (ceilMode ? stride - 1 : 0);
    auto output = numerator / stride + 1;
    if (ceilMode && calculated && output > 0 && (output - 1) * stride >= input + padBefore) {
        --output;
    }
    return output;
}

static void GetSamePadding(int64_t input, int64_t window, int64_t stride, int64_t& output, int64_t& before,
                           int64_t& after)
{
    if (stride == 0 || input == 0) {
        output = 0;
        before = 0;
        after = 0;
        return;
    }
    output = (input - 1) / stride + 1;
    const auto total = std::max(int64_t{0}, (output - 1) * stride + window - input);
    before = total / 2;
    after = total - before;
}

static uint32_t GetOutputSize(const std::string& mode, CalcAttr& value, bool ceilMode, int64_t& outputHeight,
                              int64_t& outputWidth)
{
    KERNEL_CHECK_FALSE(value.strides_h > 0 && value.strides_w > 0 && value.input_h >= 0 && value.input_w >= 0 &&
                           value.k_size_h > 0 && value.k_size_w > 0,
                       KERNEL_STATUS_PARAM_INVALID, "AvgPoolV2 requires positive strides and window dimensions.");
    if (mode == "SAME") {
        GetSamePadding(value.input_h, value.k_size_h, value.strides_h, outputHeight, value.pad_h_top,
                       value.pad_h_bottom);
        GetSamePadding(value.input_w, value.k_size_w, value.strides_w, outputWidth, value.pad_w_left,
                       value.pad_w_right);
        return KERNEL_STATUS_OK;
    }
    if (mode == "VALID") {
        value.pad_h_top = 0;
        value.pad_h_bottom = 0;
        value.pad_w_left = 0;
        value.pad_w_right = 0;
    }
    outputHeight = GetOutputDim(value.input_h, value.k_size_h, value.strides_h, value.pad_h_top, value.pad_h_bottom,
                                ceilMode, mode == "CALCULATED");
    outputWidth = GetOutputDim(value.input_w, value.k_size_w, value.strides_w, value.pad_w_left, value.pad_w_right,
                               ceilMode, mode == "CALCULATED");
    return KERNEL_STATUS_OK;
}

static void GetAttrVector(CpuKernelContext& ctx, std::vector<int64_t>& dims, std::vector<int64_t>& ksize,
                          std::vector<int64_t>& strides, std::vector<int64_t>& pads)
{
    Tensor* input_tensor = ctx.Input(0);
    auto input_shape = input_tensor->GetTensorShape();
    dims = input_shape->GetDimSizes();
    AttrValue* k_size_ptr = ctx.GetAttr("ksize");
    ksize = k_size_ptr->GetListInt();
    AttrValue* strides_ptr = ctx.GetAttr("strides");
    strides = strides_ptr->GetListInt();
    AttrValue* pads_ptr = ctx.GetAttr("pads");
    std::vector<int64_t> default_pads = {0, 0, 0, 0};
    pads = pads_ptr != nullptr ? pads_ptr->GetListInt() : default_pads;
}

static void GetAttrBool(CpuKernelContext& ctx, bool& ceil_mode, bool& global_pooling, bool& exclusive)
{
    AttrValue* ceil_mode_ptr = ctx.GetAttr("ceil_mode");
    ceil_mode = ceil_mode_ptr != nullptr ? ceil_mode_ptr->GetBool() : false;
    AttrValue* global_pooling_ptr = ctx.GetAttr("global_pooling");
    global_pooling = global_pooling_ptr != nullptr ? global_pooling_ptr->GetBool() : false;
    AttrValue* exclusive_ptr = ctx.GetAttr("exclusive");
    exclusive = exclusive_ptr != nullptr ? exclusive_ptr->GetBool() : true;
}

static void GetAttrString(CpuKernelContext& ctx, std::string& padding_mode, std::string& data_format)
{
    AttrValue* padding_mode_ptr = ctx.GetAttr("padding_mode");
    padding_mode = padding_mode_ptr != nullptr ? padding_mode_ptr->GetString() : "CALCULATED";
    AttrValue* data_format_ptr = ctx.GetAttr("data_format");
    data_format = data_format_ptr != nullptr ? data_format_ptr->GetString() : "NCHW";
}

template <typename T>
uint32_t AvgPoolV2CpuKernel::AvgPoolV2Compute(CpuKernelContext& ctx)
{
    std::vector<int64_t> dims, ksize, strides, pads;
    bool ceil_mode, global_pooling, exclusive;
    std::string padding_mode, data_format;
    GetAttrVector(ctx, dims, ksize, strides, pads);
    GetAttrBool(ctx, ceil_mode, global_pooling, exclusive);
    GetAttrString(ctx, padding_mode, data_format);
    int64_t batch = dims[IndexBatch], channels, input_h, input_w, k_size_h, k_size_w, strides_h, strides_w, pad_h_top,
            pad_w_left, pad_h_bottom, pad_w_right;
    if (data_format == "NCHW" || data_format == "NC1HWC0") {
        input_w = dims[IndexWeight], input_h = dims[IndexHeight], k_size_h = ksize[IndexHeight],
        channels = dims[IndexChannel], k_size_w = ksize[IndexWeight], strides_h = strides[IndexHeight],
        strides_w = strides[IndexWeight];
    } else if (data_format == "NHWC") {
        channels = dims[IndexWeight], input_h = dims[IndexChannel], input_w = dims[IndexHeight],
        k_size_h = ksize[IndexChannel], k_size_w = ksize[IndexHeight], strides_h = strides[IndexChannel],
        strides_w = strides[IndexHeight];
    } else {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (global_pooling) {
        k_size_h = input_h, k_size_w = input_w, pads = {0, 0, 0, 0};
        strides_h = input_h;
        strides_w = input_w;
    }
    pad_h_top = pads[IndexBatch], pad_h_bottom = pads[IndexChannel], pad_w_left = pads[IndexHeight],
    pad_w_right = pads[IndexWeight];
    int64_t output_h = 0, output_w = 0;
    struct CalcAttr getValue = {input_h,   input_w,   k_size_h,     k_size_w,   strides_h,
                                strides_w, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right};
    const auto* divisorAttr = ctx.GetAttr("divisor_override");
    const auto divisorOverride = divisorAttr == nullptr ? 0 : divisorAttr->GetInt();
    KERNEL_CHECK_FALSE(divisorOverride >= 0 && divisorOverride <= kMaxDivisorOverride, KERNEL_STATUS_PARAM_INVALID,
                       "AvgPoolV2 divisor_override must be between 0 and 255.");
    KERNEL_HANDLE_ERROR(GetOutputSize(padding_mode, getValue, ceil_mode, output_h, output_w),
                        "AvgPoolV2 output size calculation failed.");
    const CalcAttrWithOut getValueWithOut = {input_h,
                                             input_w,
                                             k_size_h,
                                             k_size_w,
                                             strides_h,
                                             strides_w,
                                             getValue.pad_h_top,
                                             getValue.pad_h_bottom,
                                             getValue.pad_w_left,
                                             getValue.pad_w_right,
                                             divisorOverride,
                                             output_h,
                                             output_w};
    const bool channelsLast = data_format == "NHWC";
    KERNEL_CHECK_FALSE(output_h >= 0 && output_w >= 0, KERNEL_STATUS_PARAM_INVALID,
                       "AvgPoolV2 output dimensions must be nonnegative.");
    return CalBatchChannel<T>(ctx, batch, channels, getValueWithOut, exclusive, channelsLast);
}

uint32_t AvgPoolV2CpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, InputNum, OutputNum), "AvgPoolV2 check input and output number failed.");
    KERNEL_CHECK_FALSE((CheckParam(ctx) == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "CheckParam failed.");
    Tensor* input_tensor = ctx.Input(0);
    DataType dt = static_cast<DataType>(input_tensor->GetDataType());
    switch (dt) {
        case DT_FLOAT:
            return AvgPoolV2Compute<float>(ctx);
        case DT_FLOAT16:
            return AvgPoolV2Compute<Eigen::half>(ctx);
        case DT_DOUBLE:
            return AvgPoolV2Compute<double>(ctx);
        default:
            KERNEL_LOG_WARN("AvgPoolV2 kernels does not support this data type [%d].", dt);
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
OPS_NN_REGISTER_CPU_KERNELV2(SAvgPoolV2, AvgPoolV2CpuKernel);
} // namespace aicpu
