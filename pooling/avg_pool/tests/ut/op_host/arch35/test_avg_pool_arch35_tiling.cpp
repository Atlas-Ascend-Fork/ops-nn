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
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ge;

namespace {

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

std::vector<int64_t> InferOutShape(const std::vector<int64_t>& shape, const std::vector<int64_t>& ksize,
                                   const std::vector<int64_t>& strides, const std::string& padding,
                                   const std::string& dataFormat)
{
    bool nchw = dataFormat == "NCHW";
    size_t hPos = nchw ? 2 : 1;
    size_t wPos = nchw ? 3 : 2;
    if (shape.size() != 4) {
        return shape;
    }
    int64_t h = shape[hPos];
    int64_t w = shape[wPos];
    auto kAt = [&](size_t pos) -> int64_t {
        if (ksize.empty()) {
            return 0;
        }
        if (ksize.size() == 1) {
            return ksize[0];
        }
        if (ksize.size() == 2) {
            return ksize[pos == hPos ? 0 : 1];
        }
        return pos < ksize.size() ? ksize[pos] : 0;
    };
    auto sAt = [&](size_t pos) -> int64_t {
        if (strides.empty()) {
            return 0;
        }
        if (strides.size() == 1) {
            return strides[0];
        }
        if (strides.size() == 2) {
            return strides[pos == hPos ? 0 : 1];
        }
        return pos < strides.size() ? strides[pos] : 0;
    };
    int64_t kh = kAt(hPos);
    int64_t kw = kAt(wPos);
    int64_t sh = sAt(hPos);
    int64_t sw = sAt(wPos);
    int64_t oh = 0;
    int64_t ow = 0;
    if (shape.size() == 4 && h >= 0 && w >= 0 && kh > 0 && kw > 0 && sh > 0 && sw > 0) {
        if (padding == "SAME") {
            oh = (h + sh - 1) / sh;
            ow = (w + sw - 1) / sw;
        } else if (padding == "VALID") {
            oh = (h - kh + sh) / sh;
            ow = (w - kw + sw) / sw;
        }
    }
    auto out = shape;
    if (out.size() == 4) {
        out[hPos] = oh;
        out[wPos] = ow;
    }
    return out;
}

void RunAvgPool(const std::vector<int64_t>& xShape, const std::vector<int64_t>& outShape,
                const std::vector<int64_t>& ksize, const std::vector<int64_t>& strides, const std::string& padding,
                const std::string& dataFormat, ge::DataType dtype = ge::DT_FLOAT,
                ge::graphStatus expected = ge::GRAPH_SUCCESS, uint64_t coreNum = 64, uint64_t ubSize = 245760,
                const std::string& opName = "AvgPool")
{
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)},
    };
    auto x = MakeStorageShape(xShape);
    auto y = MakeStorageShape(outShape);
    alignas(8) uint8_t compileInfo[512] = {};
    gert::TilingContextPara para(opName, {{x, dtype, ge::FORMAT_ND, false, nullptr, ge::FORMAT_ND}},
                                 {{y, dtype, ge::FORMAT_ND, false, nullptr, ge::FORMAT_ND}}, attrs, compileInfo,
                                 coreNum, ubSize, 4096);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_EQ(ok, expected == ge::GRAPH_SUCCESS);
}

void RunAvgPoolAuto(const std::vector<int64_t>& xShape, const std::vector<int64_t>& ksize,
                    const std::vector<int64_t>& strides, const std::string& padding, const std::string& dataFormat,
                    ge::DataType dtype = ge::DT_FLOAT, ge::graphStatus expected = ge::GRAPH_SUCCESS)
{
    auto out = InferOutShape(xShape, ksize, strides, padding, dataFormat);
    RunAvgPool(xShape, out, ksize, strides, padding, dataFormat, dtype, expected);
}
} // namespace

class AvgPoolArch35Tiling : public testing::Test {};

TEST_F(AvgPoolArch35Tiling, nchw_small_fp32_same)
{
    RunAvgPoolAuto({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_fp16_valid)
{
    RunAvgPoolAuto({2, 16, 32, 32}, {1, 1, 3, 3}, {1, 1, 1, 1}, "VALID", "NCHW", ge::DT_FLOAT16);
}

TEST_F(AvgPoolArch35Tiling, nchw_small_bf16_asymmetric)
{
    RunAvgPoolAuto({4, 8, 24, 24}, {1, 1, 2, 3}, {1, 1, 1, 2}, "SAME", "NCHW", ge::DT_BF16);
}

TEST_F(AvgPoolArch35Tiling, nchw_small_hw_kernel_stride_2)
{
    RunAvgPoolAuto({8, 32, 64, 64}, {5, 3}, {2, 1}, "VALID", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_global_1x1_output)
{
    RunAvgPoolAuto({1, 1, 5, 5}, {1, 1, 5, 5}, {1, 1, 1, 1}, "VALID", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_global_large_kernel)
{
    RunAvgPoolAuto({1, 1, 5, 5}, {1, 1, 7, 7}, {1, 1, 5, 5}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_fp32_same)
{
    RunAvgPoolAuto({4, 64, 64, 64}, {1, 2, 2, 1}, {1, 1, 1, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_fp16_valid)
{
    RunAvgPoolAuto({8, 32, 32, 32}, {1, 3, 3, 1}, {1, 1, 1, 1}, "VALID", "NHWC", ge::DT_FLOAT16);
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_bf16_asymmetric)
{
    RunAvgPoolAuto({4, 24, 24, 16}, {1, 2, 3, 1}, {1, 1, 2, 1}, "SAME", "NHWC", ge::DT_BF16);
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_large_channels)
{
    RunAvgPoolAuto({1, 16, 16, 256}, {1, 2, 2, 1}, {1, 1, 1, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nchw_big_kernel_selected)
{
    RunAvgPoolAuto({2, 1, 2048, 2048}, {1, 1, 16, 16}, {1, 1, 32, 32}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nhwc_big_kernel_selected)
{
    RunAvgPoolAuto({1, 2048, 2048, 64}, {1, 16, 16, 1}, {1, 32, 32, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, simt_selected_nchw)
{
    RunAvgPoolAuto({64, 1, 64, 64}, {1, 1, 2, 2}, {1, 1, 4, 1}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, invalid_rank_rejected)
{
    RunAvgPool({64, 64, 64}, {64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_output_rank_rejected)
{
    RunAvgPool({1, 64, 64, 64}, {64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT,
               ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_dtype_rejected)
{
    RunAvgPoolAuto({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_format_rejected)
{
    auto out = InferOutShape({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
    RunAvgPool({1, 64, 64, 64}, out, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCDHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_padding_rejected)
{
    auto out = InferOutShape({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
    RunAvgPool({1, 64, 64, 64}, out, {1, 1, 2, 2}, {1, 1, 1, 1}, "CALCULATED", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_ksize_size_rejected)
{
    auto out = InferOutShape({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
    RunAvgPool({1, 64, 64, 64}, out, {2, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_stride_size_rejected)
{
    auto out = InferOutShape({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
    RunAvgPool({1, 64, 64, 64}, out, {1, 1, 2, 2}, {1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_zero_stride_rejected)
{
    auto out = InferOutShape({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
    RunAvgPool({1, 64, 64, 64}, out, {1, 1, 2, 2}, {1, 1, 0, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_zero_kernel_rejected)
{
    auto out = InferOutShape({1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
    RunAvgPool({1, 64, 64, 64}, out, {1, 1, 0, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_output_shape_same_rejected)
{
    RunAvgPool({1, 64, 64, 64}, {1, 64, 32, 32}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT,
               ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_output_shape_valid_rejected)
{
    RunAvgPool({1, 64, 64, 64}, {1, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "VALID", "NCHW", ge::DT_FLOAT,
               ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_n_dim_mismatch_rejected)
{
    RunAvgPool({1, 64, 64, 64}, {2, 64, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT,
               ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, invalid_c_dim_mismatch_rejected)
{
    RunAvgPool({1, 64, 64, 64}, {1, 32, 64, 64}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT,
               ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, nchw_small_same_tiny_output_divisor_ub)
{
    RunAvgPoolAuto({1, 16, 2, 2}, {1, 1, 3, 3}, {1, 1, 1, 1}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_same_large_output_split_cols)
{
    RunAvgPoolAuto({1, 16, 150, 150}, {1, 1, 3, 3}, {1, 1, 1, 1}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_small_ub_narrow_output)
{
    RunAvgPool({1, 6, 64, 8}, {1, 6, 64, 8}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT,
               ge::GRAPH_SUCCESS, 64, 8192);
}

TEST_F(AvgPoolArch35Tiling, nchw_small_simt_threshold_fallback)
{
    RunAvgPoolAuto({64, 1, 120, 120}, {1, 1, 60, 60}, {1, 1, 1, 64}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_single_dim_kernel_stride) { RunAvgPoolAuto({1, 16, 4, 4}, {2}, {1}, "SAME", "NCHW"); }

TEST_F(AvgPoolArch35Tiling, nchw_output_one_smaller_kernel_refine)
{
    RunAvgPoolAuto({1, 64, 10, 10}, {1, 1, 2, 2}, {1, 1, 10, 10}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_zero_input_size_rejected)
{
    RunAvgPool({1, 0, 2, 2}, {1, 16, 2, 2}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, nchw_zero_output_size_rejected)
{
    RunAvgPool({1, 16, 2, 2}, {1, 0, 2, 2}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW", ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(AvgPoolArch35Tiling, nchw_small_medium_width_scatter_single_row)
{
    RunAvgPoolAuto({1, 16, 4, 128}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_large_width_copy_single_row)
{
    RunAvgPoolAuto({1, 16, 4, 300}, {1, 1, 2, 2}, {1, 1, 1, 1}, "SAME", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nchw_small_large_kernel_gather_single_kernel)
{
    RunAvgPoolAuto({1, 16, 64, 64}, {1, 1, 16, 16}, {1, 1, 1, 1}, "VALID", "NCHW");
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_large_same_divisor_buffer_split)
{
    RunAvgPoolAuto({1, 150, 150, 16}, {1, 3, 3, 1}, {1, 1, 1, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_batch_split_modes)
{
    RunAvgPoolAuto({8, 2, 2, 8}, {1, 3, 3, 1}, {1, 1, 1, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_large_width_copy_single_row)
{
    RunAvgPoolAuto({1, 4, 32, 12}, {1, 2, 2, 1}, {1, 1, 1, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_small_rows_split_gather_multi_row)
{
    RunAvgPoolAuto({1, 500, 4, 8}, {1, 3, 3, 1}, {1, 1, 1, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_big_kernel_split_h)
{
    RunAvgPoolAuto({1, 64, 64, 1024}, {1, 16, 4, 1}, {1, 32, 32, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_big_kernel_channel_align_and_split_w)
{
    RunAvgPoolAuto({1, 64, 64, 4096}, {1, 16, 16, 1}, {1, 32, 32, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, nhwc_big_kernel_split_c)
{
    RunAvgPoolAuto({1, 64, 64, 16384}, {1, 16, 16, 1}, {1, 32, 32, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, simt_nhwc_int32_tiling_key)
{
    RunAvgPoolAuto({1, 256, 256, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, simt_nhwc_int64_tiling_key)
{
    RunAvgPoolAuto({1, 65536, 65536, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}, "SAME", "NHWC");
}

TEST_F(AvgPoolArch35Tiling, simt_nchw_int64_tiling_key)
{
    RunAvgPoolAuto({64, 1, 32768, 32768}, {1, 1, 2, 2}, {1, 1, 4, 1}, "SAME", "NCHW");
}
