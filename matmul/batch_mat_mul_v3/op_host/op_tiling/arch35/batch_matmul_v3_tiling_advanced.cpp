/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_tiling_advanced.cpp
 * \brief BatchMatMulV3 tiling implementation.
 */

#include "batch_matmul_v3_tiling_advanced.h"

#include <limits>

#include "register/op_def_registry.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/common/op_host/op_tiling/debug_tiling.h"

#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_cfg.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_compile_info_advanced.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {

// ====== Phase 7: ValidateBias (bias[-1]==c[-1] by base, bias[-2]==1 by BMM) ======
ge::graphStatus BatchMatMulV3Tiling::ValidateBias()
{
    if (MatMulV3Tiling::ValidateBias() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (!args_.hasBias) {
        return ge::GRAPH_SUCCESS;
    }
    auto biasShape = context_->GetInputShape(2)->GetOriginShape();
    size_t biasDims = biasShape.GetDimNum();
    if (biasDims >= NUM_TWO && biasShape[biasDims - NO_BATCH_SHAPE_DIM] != 1) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            args_.opName, "bias", Ops::Base::ToString(biasShape).c_str(),
            Ops::NN::FormatString("%s of %s must be equal to %d", "M-axis", "bias", 1).c_str());
        return ge::GRAPH_FAILED;
    }
    // bias with batch-axis should not merge batch into M axis, otherwise batch-axis check of bias will fail
    batchInfo_.biasWithBatch = biasDims > NO_BATCH_SHAPE_DIM;
    return ge::GRAPH_SUCCESS;
}

// ====== Phase 8-1: ExtractMatrixBatchInfo ======
static bool CalcBatchProduct(const uint64_t (&dims)[MAX_BATCH_AXES], size_t count, uint64_t& product)
{
    product = 1UL;
    for (size_t i = 0; i < count; ++i) {
        if (dims[i] != 0UL && product > std::numeric_limits<uint64_t>::max() / dims[i]) {
            return false;
        }
        product *= dims[i];
    }
    return true;
}

static void FillBatchDims(const gert::Shape& shape, size_t dims, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3,
                          uint64_t& d4, uint64_t& d5)
{
    const size_t batchAxes = dims > NO_BATCH_SHAPE_DIM ? dims - NO_BATCH_SHAPE_DIM : 0UL;
    auto pick = [&shape, dims, batchAxes](size_t outerIdx) -> uint64_t {
        const size_t axisFromOuter = BATCH_DIM_MAX - outerIdx;
        if (batchAxes < axisFromOuter) {
            return 1UL;
        }
        return static_cast<uint64_t>(shape.GetDim(dims - axisFromOuter - NO_BATCH_SHAPE_DIM));
    };
    d0 = pick(0);
    d1 = pick(1);
    d2 = pick(2);
    d3 = pick(3);
    d4 = pick(4);
    d5 = pick(5);
}

ge::graphStatus BatchMatMulV3Tiling::ExtractMatrixBatchInfo()
{
    auto aShape = context_->GetInputShape(0)->GetOriginShape();
    auto bShape = context_->GetInputShape(1)->GetOriginShape();
    auto cShape = context_->GetOutputShape(0)->GetOriginShape();

    size_t aDims = aShape.GetDimNum();
    size_t bDims = bShape.GetDimNum();
    size_t cDims = cShape.GetDimNum();
    // 仅 Ascend 950/960（DAV_3510/DAV_9201/DAV_9202）支持 6 个 batch 轴（8 维）；
    // Atlas A2/A3（DAV_2201）及其他产品保持 6 维
    const bool isSixBatchDimArch = (arch_ == Ops::Base::DAV_3510) || (arch_ == Ops::Base::DAV_9201) ||
                                   (arch_ == Ops::Base::DAV_9202);
    const uint64_t maxShapeDims = isSixBatchDimArch ? BATCH_DIM_MAX_BMM_V3 : BATCH_DIM_MAX;
    if (aDims > maxShapeDims || bDims > maxShapeDims || cDims > maxShapeDims) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            args_.opName, "self, mat2, out", Ops::NN::FormatString("%zu, %zu, %zu", aDims, bDims, cDims).c_str(),
            Ops::NN::FormatString("The shape dims of %s must be %s %llu", "self, mat2, out", "less than or equal to",
                                  maxShapeDims)
                .c_str());
        return ge::GRAPH_FAILED;
    }
    FillBatchDims(aShape, aDims, batchInfo_.batchA0, batchInfo_.batchA1, batchInfo_.batchA2, batchInfo_.batchA3,
                  batchInfo_.batchA4, batchInfo_.batchA5);
    FillBatchDims(bShape, bDims, batchInfo_.batchB0, batchInfo_.batchB1, batchInfo_.batchB2, batchInfo_.batchB3,
                  batchInfo_.batchB4, batchInfo_.batchB5);
    FillBatchDims(cShape, cDims, batchInfo_.batchC0, batchInfo_.batchC1, batchInfo_.batchC2, batchInfo_.batchC3,
                  batchInfo_.batchC4, batchInfo_.batchC5);
    const uint64_t batchADims[MAX_BATCH_AXES] = {batchInfo_.batchA0, batchInfo_.batchA1, batchInfo_.batchA2,
                                                 batchInfo_.batchA3, batchInfo_.batchA4, batchInfo_.batchA5};
    const uint64_t batchBDims[MAX_BATCH_AXES] = {batchInfo_.batchB0, batchInfo_.batchB1, batchInfo_.batchB2,
                                                 batchInfo_.batchB3, batchInfo_.batchB4, batchInfo_.batchB5};
    const uint64_t batchCDims[MAX_BATCH_AXES] = {batchInfo_.batchC0, batchInfo_.batchC1, batchInfo_.batchC2,
                                                 batchInfo_.batchC3, batchInfo_.batchC4, batchInfo_.batchC5};
    if (!CalcBatchProduct(batchADims, MAX_BATCH_AXES, batchInfo_.batchA) ||
        !CalcBatchProduct(batchBDims, MAX_BATCH_AXES, batchInfo_.batchB) ||
        !CalcBatchProduct(batchCDims, MAX_BATCH_AXES, batchInfo_.batchC)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "self, mat2, out",
            Ops::NN::FormatString("%s, %s, %s", Ops::Base::ToString(aShape).c_str(),
                                  Ops::Base::ToString(bShape).c_str(), Ops::Base::ToString(cShape).c_str())
                .c_str(),
            "The product of batch axes of self, mat2, out overflows uint64");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ====== Phase 8-2: ValidateMatrixBatchInfo ======
ge::graphStatus BatchMatMulV3Tiling::ValidateMatrixBatchInfo()
{
    constexpr uint64_t MAX_BATCH_DIM_ALL = std::numeric_limits<uint32_t>::max();
    bool isBatchZero = (batchInfo_.batchA == 0UL || batchInfo_.batchB == 0UL);
    if (isBatchZero || batchInfo_.batchA > MAX_BATCH_DIM_ALL || batchInfo_.batchB > MAX_BATCH_DIM_ALL ||
        batchInfo_.batchC > MAX_BATCH_DIM_ALL) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "x1, x2, y",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(context_->GetInputShape(0)->GetOriginShape()).c_str(),
                                  Ops::Base::ToString(context_->GetInputShape(1)->GetOriginShape()).c_str())
                .c_str(),
            Ops::NN::FormatString("%s of %s must be a positive number and fit in uint32", "Batch-axis", "x1, x2, y")
                .c_str());
        return ge::GRAPH_FAILED;
    }

    if (batchInfo_.batchA > static_cast<uint64_t>(INT32_MAX) || batchInfo_.batchB > static_cast<uint64_t>(INT32_MAX) ||
        batchInfo_.batchC > static_cast<uint64_t>(INT32_MAX)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "self, mat2",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(context_->GetInputShape(0)->GetOriginShape()).c_str(),
                                  Ops::Base::ToString(context_->GetInputShape(1)->GetOriginShape()).c_str())
                .c_str(),
            Ops::NN::FormatString("%s of %s must not exceed %d", "The product of batch-axis", "self, mat2", INT32_MAX)
                .c_str());
        return ge::GRAPH_FAILED;
    }

    if (args_.kValue == 0UL && batchInfo_.batchC > static_cast<uint64_t>(INT32_MAX) / (args_.mValue * args_.nValue)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            args_.opName, "y", Ops::Base::ToString(context_->GetOutputShape(0)->GetOriginShape()).c_str(),
            "The number of output elements must not exceed INT32_MAX when K is zero");
        return ge::GRAPH_FAILED;
    }

    MergeBatchAndMAxis(batchInfo_);

    bool batch3Invalid = batchInfo_.batchA3 != batchInfo_.batchB3 && batchInfo_.batchA3 != 1UL &&
                         batchInfo_.batchB3 != 1UL;
    bool batch2Invalid = batchInfo_.batchA2 != batchInfo_.batchB2 && batchInfo_.batchA2 != 1UL &&
                         batchInfo_.batchB2 != 1UL;
    bool batch1Invalid = batchInfo_.batchA1 != batchInfo_.batchB1 && batchInfo_.batchA1 != 1UL &&
                         batchInfo_.batchB1 != 1UL;
    bool batch0Invalid = batchInfo_.batchA0 != batchInfo_.batchB0 && batchInfo_.batchA0 != 1UL &&
                         batchInfo_.batchB0 != 1UL;
    bool batch4Invalid = batchInfo_.batchA4 != batchInfo_.batchB4 && batchInfo_.batchA4 != 1UL &&
                         batchInfo_.batchB4 != 1UL;
    bool batch5Invalid = batchInfo_.batchA5 != batchInfo_.batchB5 && batchInfo_.batchA5 != 1UL &&
                         batchInfo_.batchB5 != 1UL;
    if (batch3Invalid || batch2Invalid || batch1Invalid || batch0Invalid || batch4Invalid || batch5Invalid) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            args_.opName, "self, mat2",
            Ops::NN::FormatString("%s, %s", Ops::Base::ToString(context_->GetInputShape(0)->GetOriginShape()).c_str(),
                                  Ops::Base::ToString(context_->GetInputShape(1)->GetOriginShape()).c_str())
                .c_str(),
            Ops::NN::FormatString(
                "The batch-axis of %s must meet the broadcast principle: The batch-axis in the corresponding "
                "positions must be equal, or one of the batch-axis in the corresponding positions must be 1",
                "self, mat2")
                .c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ====== Phase 8-3: ExtractOptionalBatchInfo (bias batch extraction) ======
ge::graphStatus BatchMatMulV3Tiling::ExtractOptionalBatchInfo()
{
    if (args_.hasBias) {
        auto biasShape = context_->GetInputShape(2)->GetOriginShape();
        size_t biasDims = biasShape.GetDimNum();
        uint64_t batchBias3 = 1UL;
        uint64_t batchBias2 = 1UL;
        uint64_t batchBias1 = 1UL;
        uint64_t batchBias0 = 1UL;
        uint64_t batchBias4 = 1UL;
        uint64_t batchBias5 = 1UL;
        if (biasDims > NUM_TWO) {
            FillBatchDims(biasShape, biasDims, batchBias0, batchBias1, batchBias2, batchBias3, batchBias4, batchBias5);
        }
        const uint64_t batchBiasDims[MAX_BATCH_AXES] = {batchBias0, batchBias1, batchBias2,
                                                        batchBias3, batchBias4, batchBias5};
        if (!CalcBatchProduct(batchBiasDims, MAX_BATCH_AXES, batchInfo_.batchBias)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(args_.opName, "bias", Ops::Base::ToString(biasShape).c_str(),
                                                   "The product of batch axes of bias overflows uint64");
            return ge::GRAPH_FAILED;
        }
    }
    args_.batchInfo = &batchInfo_;
    return ge::GRAPH_SUCCESS;
}

// ====== Phase 9: ValidateOptionalBatchInfo (bias batch-axis validation) ======
ge::graphStatus BatchMatMulV3Tiling::ValidateOptionalBatchInfo()
{
    if (!args_.hasBias) {
        return ge::GRAPH_SUCCESS;
    }
    auto biasShape = context_->GetInputShape(2)->GetOriginShape();
    size_t biasDims = biasShape.GetDimNum();
    if (biasDims > NUM_TWO) {
        auto outputShape = context_->GetOutputShape(0)->GetOriginShape();
        uint64_t batchBias0 = 1UL;
        uint64_t batchBias1 = 1UL;
        uint64_t batchBias2 = 1UL;
        uint64_t batchBias3 = 1UL;
        uint64_t batchBias4 = 1UL;
        uint64_t batchBias5 = 1UL;
        FillBatchDims(biasShape, biasDims, batchBias0, batchBias1, batchBias2, batchBias3, batchBias4, batchBias5);
        if (!(batchBias5 == batchInfo_.batchC5 && batchBias4 == batchInfo_.batchC4 &&
              batchBias3 == batchInfo_.batchC3 && batchBias2 == batchInfo_.batchC2 &&
              batchBias1 == batchInfo_.batchC1 && batchBias0 == batchInfo_.batchC0)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                args_.opName, "bias, out",
                Ops::NN::FormatString("%s, %s", Ops::Base::ToString(biasShape).c_str(),
                                      Ops::Base::ToString(outputShape).c_str())
                    .c_str(),
                Ops::NN::FormatString("%s of %s must be equal to %s of %s", "Batch-axis", "bias", "batch-axis", "out")
                    .c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ====== Phase 10: Registry priorities ======
std::vector<int32_t> BatchMatMulV3Tiling::GetRegistryPriorities(NpuArch npuArch) const
{
    return strategy::GetBatchMatMulV3Priorities(npuArch);
}

void BatchMatMulV3Tiling::MergeBatchAndMAxis(MatMulV3BatchInfo& batchInfo)
{
    if (batchInfo.biasWithBatch || batchInfo.batchB != 1UL || args_.isATrans) {
        return;
    }
    if (batchInfo.batchA > static_cast<uint64_t>(INT32_MAX) / args_.mValue) {
        OP_LOGI(args_.opName,
                "m value will exceed int32 max value after merge axis, stop merging: m=%lu, batchA=%lu, merged m=%lu, "
                "int32 max=%d.",
                args_.mValue, batchInfo.batchA, batchInfo.batchA * args_.mValue, INT32_MAX);
        return;
    }
    OP_LOGD(args_.opName, "Merge Batch and M axis");
    args_.mValue = batchInfo.batchA * args_.mValue;
    batchInfo.batchA5 = 1UL;
    batchInfo.batchA4 = 1UL;
    batchInfo.batchA3 = 1UL;
    batchInfo.batchA2 = 1UL;
    batchInfo.batchA1 = 1UL;
    batchInfo.batchA0 = 1UL;
    batchInfo.batchA = 1UL;
    batchInfo.batchC5 = 1UL;
    batchInfo.batchC4 = 1UL;
    batchInfo.batchC3 = 1UL;
    batchInfo.batchC2 = 1UL;
    batchInfo.batchC1 = 1UL;
    batchInfo.batchC0 = 1UL;
    batchInfo.batchC = 1UL;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
