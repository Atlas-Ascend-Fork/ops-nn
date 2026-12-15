/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_batch_mat_mul_einsum_tiling.cpp
 * \brief
 */
#include "transpose_batch_mat_mul_einsum_tiling.h"
#include "transpose_batch_mat_mul_tiling.h"
#include "util/math_util.h"
#include "log/log.h"
#include "op_host/tiling_key.h"
#include "error_util.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/common/op_host/op_tiling/debug_tiling.h"
#include "platform/platform_infos_def.h"
#include "../../op_kernel/transpose_batch_mat_mul_tiling_key.h"

#include <tiling/platform/platform_ascendc.h>

using namespace optiling::transpose_batch_mat_mul;

namespace {} // namespace

namespace optiling {
namespace transpose_batch_mat_mul {

constexpr size_t INDEX_ENABLE_HF32 = 3;

static bool IsHf32Enabled(const gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() <= INDEX_ENABLE_HF32) {
        return false;
    }
    const auto* enableHf32 = attrs->GetAttrPointer<bool>(INDEX_ENABLE_HF32);
    return enableHf32 != nullptr && *enableHf32;
}

inline static ge::graphStatus CheckInputArgs(gert::TilingContext* context)
{
    constexpr size_t INDEX_X1 = 0;
    constexpr size_t INDEX_X2 = 1;
    constexpr size_t INDEX_BIAS = 2;
    constexpr size_t INDEX_SCALE = 3;
    constexpr size_t INDEX_BATCHSPLIT_FACTOR = 4;
    constexpr size_t ATTR_NUM = 5;
    constexpr int32_t EINSUM_SUPPORT_BATCHSPLIT_FACTOR = 1;
    const auto* x1Desc = context->GetInputDesc(INDEX_X1);
    const auto* x2Desc = context->GetInputDesc(INDEX_X2);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(INDEX_X1));
    OPS_CHECK_NULL_WITH_CONTEXT(context, x2Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(INDEX_X2));
    const auto x1Format = ge::GetPrimaryFormat(x1Desc->GetStorageFormat());
    const auto x2Format = ge::GetPrimaryFormat(x2Desc->GetStorageFormat());
    OP_TILING_CHECK(x1Format != ge::FORMAT_ND || x2Format != ge::FORMAT_ND,
                    OP_LOGI(context->GetNodeName(), "PpMatmulEinsum requires ND storage for x1 and x2."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK((context->GetOptionalInputShape(INDEX_BIAS) != nullptr ||
                     context->GetOptionalInputShape(INDEX_SCALE) != nullptr),
                    OP_LOGI(context->GetNodeName(), "PpMatmulEinsum not support bias or scale."),
                    return ge::GRAPH_FAILED);
    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputDesc(0));
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    if (attrs->GetAttrNum() > INDEX_ENABLE_HF32) {
        OPS_CHECK_NULL_WITH_CONTEXT(context, attrs->GetAttrPointer<bool>(INDEX_ENABLE_HF32));
    }
    if (IsHf32Enabled(context)) {
        auto* platformInfo = context->GetPlatformInfo();
        OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
        const auto socVersion = platform_ascendc::PlatformAscendC(platformInfo).GetSocVersion();
        OP_TILING_CHECK(socVersion != platform_ascendc::SocVersion::ASCEND910B ||
                            x1Desc->GetDataType() != ge::DT_FLOAT || x2Desc->GetDataType() != ge::DT_FLOAT,
                        OP_LOGI(context->GetNodeName(), "PpMatmulEinsum HF32 requires FP32 inputs on Ascend910B."),
                        return ge::GRAPH_FAILED);
    }
    if (attrs->GetAttrNum() >= ATTR_NUM) {
        const auto* batchSplitFactor = attrs->GetAttrPointer<int32_t>(INDEX_BATCHSPLIT_FACTOR);
        OPS_CHECK_NULL_WITH_CONTEXT(context, batchSplitFactor);
        OP_TILING_CHECK(*batchSplitFactor != EINSUM_SUPPORT_BATCHSPLIT_FACTOR,
                        OP_LOGI(context->GetNodeName(), "PpMatmulEinsum only support batch_split_factor=1."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsPpMatmulEinsumMode(gert::TilingContext* context)
{
    constexpr size_t INDEX_PERM_X1 = 0;
    constexpr size_t INDEX_PERM_X2 = 1;
    constexpr size_t BATCH_IDX = 0;
    constexpr size_t K_IDX = 2;
    constexpr size_t ALLOW_DIM = 3;
    constexpr int64_t SUPPORTED_INNER_AXIS = 65536;
    if (CheckInputArgs(context) != ge::GRAPH_SUCCESS) {
        OP_LOGI(context->GetNodeName(), "Current scenario does not support PpMatmulEinsum.");
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGI(context->GetNodeName(), "attrs is nullptr."), return ge::GRAPH_FAILED);
    auto x1PermList = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_PERM_X1);
    auto x2PermList = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_PERM_X2);
    OP_TILING_CHECK(
        (x1PermList == nullptr) || (x2PermList == nullptr) || (x1PermList->GetData() == nullptr) ||
            (x2PermList->GetData() == nullptr) || (x1PermList->GetSize() != ALLOW_DIM) ||
            (x2PermList->GetSize() != ALLOW_DIM),
        OP_LOGI(context->GetNodeName(), "perm lists are invalid, size must be %zu.", static_cast<size_t>(ALLOW_DIM)),
        return ge::GRAPH_FAILED);
    const int64_t* permX1 = static_cast<const int64_t*>(x1PermList->GetData());
    const int64_t* permX2 = static_cast<const int64_t*>(x2PermList->GetData());
    auto isValidPerm = [](const int64_t* perm, size_t dim) -> bool {
        for (size_t i = 0; i < dim; ++i) {
            if ((perm[i] < 0) || (perm[i] >= static_cast<int64_t>(dim))) {
                return false;
            }
        }
        return true;
    };
    OP_TILING_CHECK(!isValidPerm(permX1, ALLOW_DIM) || !isValidPerm(permX2, ALLOW_DIM),
                    OP_LOGI(context->GetNodeName(), "perm lists are invalid, each element must be in [0, 2]."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK((PermDecode(permX1, x1PermList->GetSize()) != 213L),
                    OP_LOGI(context->GetNodeName(), "PpMatmulEinsum only support permA={1,0,2}."),
                    return ge::GRAPH_FAILED);
    const int64_t permX2Code = PermDecode(permX2, x2PermList->GetSize());
    OP_TILING_CHECK((permX2Code != 123L) && (permX2Code != 132L),
                    OP_LOGI(context->GetNodeName(), "PpMatmulEinsum only support permB={0,1,2} or {0,2,1}."),
                    return ge::GRAPH_FAILED);
    const gert::Shape& x1Shape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape& x2Shape = context->GetInputShape(1)->GetOriginShape();
    const size_t x1DimNum = x1Shape.GetDimNum();
    const size_t x2DimNum = x2Shape.GetDimNum();
    OP_TILING_CHECK(
        (x1DimNum != ALLOW_DIM) || (x2DimNum != ALLOW_DIM),
        OP_LOGI(context->GetNodeName(), "PpMatmulEinsum requires 3-D inputs, got %zu and %zu.", x1DimNum, x2DimNum),
        return ge::GRAPH_FAILED);
    const int64_t batch = x1Shape[permX1[BATCH_IDX]];
    const int64_t k = x1Shape[permX1[K_IDX]];
    if (k >= SUPPORTED_INNER_AXIS || batch * k >= SUPPORTED_INNER_AXIS) {
        OP_LOGI(context->GetNodeName(), "When K > 65535 or Batch*K > 65535, hit PpMatmulEinsum.");
        return ge::GRAPH_SUCCESS;
    }
    if (permX2Code == 132L) {
        OP_LOGI(context->GetNodeName(), "When PermX2 = [0, 2, 1], hit PpMatmulEinsum.");
        return ge::GRAPH_SUCCESS;
    }
    if ((context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT) &&
        (context->GetInputDesc(1)->GetDataType() == ge::DT_FLOAT) &&
        (context->GetOutputDesc(0)->GetDataType() == ge::DT_FLOAT)) {
        OP_LOGI(context->GetNodeName(), "When input and output are Fp32, hit PpMatmulEinsum.");
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGI(context->GetNodeName(), "Current scenario does not support PpMatmulEinsum.");
    return ge::GRAPH_FAILED;
}

bool GetCloseKShiftFlag(const gert::TilingContext* context)
{
    if (context->GetDeterministicLevel() == INT32_MAX) {
        OP_LOGW(context->GetNodeName(), "GetDeterministicLevel() failed.");
        OP_LOGI(context->GetNodeName(), "GetCloseKShiftFlag: false");
        return false;
    }
    if (context->GetDeterministic() == 1 && context->GetDeterministicLevel() > 1) {
        OP_LOGI(context->GetNodeName(), "GetCloseKShiftFlag: true");
        return true;
    }
    const char* closeKShiftFlag = std::getenv("CLOSE_MATMUL_K_SHIFT");
    if (closeKShiftFlag != nullptr && strcmp(closeKShiftFlag, "1") == 0) {
        OP_LOGI(context->GetNodeName(), "GetCloseKShiftFlag: true");
        return true;
    }
    OP_LOGI(context->GetNodeName(), "GetCloseKShiftFlag: false");
    return false;
}

ge::graphStatus TransposeBatchMatMulEinsumTiling::DoTiling()
{
    auto inputDType = context_->GetInputDesc(0)->GetDataType();
    matMulInfo_.sizeInDtype = ge::GetSizeByDataType(inputDType);
    matMulInfo_.isInt8 = isQuantBatchMatmulV3_;
    matMulInfo_.isQuantBatchMatmulV3 = isQuantBatchMatmulV3_;
    if (GetHardwareInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (!GetMatMulInfo()) {
        return ge::GRAPH_FAILED;
    }
    OP_TILING_CHECK(!GetTilingKey(), OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetTilingKey failed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!GetMatMulTilingData(),
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetMatMulTilingData failed"),
                    return ge::GRAPH_FAILED);
    // QuantBatchMatmulV3 only reuses the split; its own PostTiling writes tiling key 13.
    if (isQuantBatchMatmulV3_) {
        PrintTiling();
        return ge::GRAPH_SUCCESS;
    }
    ge::graphStatus ret = PostTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "PpMatmulEinsum PostTiling failed, rc=%d",
                               static_cast<int32_t>(ret));
        return ret;
    }
    PrintTiling();
    return ge::GRAPH_SUCCESS;
}

bool TransposeBatchMatMulEinsumTiling::GetMatMulInfo()
{
    constexpr uint64_t NO_BATCH_DIM_SUM = 2;
    if (!isQuantBatchMatmulV3_) {
        OP_TILING_CHECK(hardwareInfo_.socVersion != platform_ascendc::SocVersion::ASCEND910B,
                        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "unsupported platform."), return false);
    }
    constexpr size_t indexA = 0;
    constexpr size_t indexB = 1;
    constexpr size_t indexC = 0;
    const auto inputAStorageShape = isQuantBatchMatmulV3_ ? context_->GetInputShape(indexA)->GetOriginShape() :
                                                            context_->GetInputShape(indexA)->GetStorageShape();
    const auto outputCStorageShape = isQuantBatchMatmulV3_ ? context_->GetOutputShape(indexC)->GetOriginShape() :
                                                             context_->GetOutputShape(indexC)->GetStorageShape();

    if (isQuantBatchMatmulV3_) {
        if (inputAStorageShape.GetDimNum() == NO_BATCH_DIM_SUM) {
            matMulInfo_.batchSize = 1;
            matMulInfo_.m = static_cast<uint32_t>(inputAStorageShape[0]);
            matMulInfo_.k = static_cast<uint32_t>(inputAStorageShape[1]);
            matMulInfo_.n = static_cast<uint32_t>(outputCStorageShape[1]);
        } else {
            matMulInfo_.batchSize = static_cast<uint32_t>(inputAStorageShape[0]);
            matMulInfo_.m = static_cast<uint32_t>(inputAStorageShape[1]);
            matMulInfo_.k = static_cast<uint32_t>(inputAStorageShape[NO_BATCH_DIM_SUM]);
            matMulInfo_.n = static_cast<uint32_t>(outputCStorageShape[1]);
        }
    } else {
        matMulInfo_.m = static_cast<uint32_t>(inputAStorageShape[0]);
        matMulInfo_.batchSize = static_cast<uint32_t>(inputAStorageShape[1]);
        matMulInfo_.k = static_cast<uint32_t>(inputAStorageShape[2]);
        matMulInfo_.n = static_cast<uint32_t>(outputCStorageShape[2]);
    }
    matMulInfo_.dtypeA = context_->GetInputDesc(indexA)->GetDataType();
    matMulInfo_.dtypeB = context_->GetInputDesc(indexB)->GetDataType();
    matMulInfo_.dtypeC = context_->GetOutputDesc(indexC)->GetDataType();

    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "attrs is null."), return false);

    if (isQuantBatchMatmulV3_) {
        // QBMM attrs: [0] dtype, [1] transpose_x1, [2] transpose_x2, not TBMM perm lists.
        constexpr size_t indexAttrTransA = 1;
        constexpr size_t indexAttrTransB = 2;
        auto transposeX1Ptr = attrs->GetAttrPointer<bool>(indexAttrTransA);
        auto transposeX2Ptr = attrs->GetAttrPointer<bool>(indexAttrTransB);
        matMulInfo_.transA = (transposeX1Ptr != nullptr && *transposeX1Ptr) ? 1UL : 0UL;
        matMulInfo_.transB = (transposeX2Ptr != nullptr && *transposeX2Ptr) ? 1UL : 0UL;
        return true;
    }

    OP_TILING_CHECK((matMulInfo_.formatA != ge::Format::FORMAT_ND || matMulInfo_.formatB != ge::Format::FORMAT_ND ||
                     matMulInfo_.formatC != ge::Format::FORMAT_ND),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "unsupported format, only support ND"),
                    return false);

    bPermList_ = attrs->GetAttrPointer<gert::ContinuousVector>(1);
    OP_TILING_CHECK((bPermList_ == nullptr || bPermList_->GetData() == nullptr),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "permX2 is null."), return false);

    const int64_t* permX2 = static_cast<const int64_t*>(bPermList_->GetData());
    // 2 is the lexicographic code of permList, 2 -> [1,0,2].
    matMulInfo_.transA = 2;
    matMulInfo_.transB = PermDecode(permX2, bPermList_->GetSize()) == 123L ? 0 : 1;
    return true;
}

bool TransposeBatchMatMulEinsumTiling::GetTilingKey()
{
    if (isQuantBatchMatmulV3_) {
        return true;
    }
    uint64_t batchSplitMode = 0;
    const uint64_t ppMatmulMode = IsHf32Enabled(context_) ? TRANSPOSE_BATCH_MAT_MUL_PP_MAT_MUL_EINSUM_MODE_HF32 :
                                                            TRANSPOSE_BATCH_MAT_MUL_PP_MAT_MUL_EINSUM_MODE_TRUE;
    uint64_t tilingKey = GET_TPL_TILING_KEY(batchSplitMode, ppMatmulMode, matMulInfo_.transA, matMulInfo_.transB);
    ppMatmulDefaultTilingData_.tilingKey = tilingKey;
    OP_LOGI(context_->GetNodeName(), "tilingKey: %ld.", tilingKey);
    return true;
}

ge::graphStatus TransposeBatchMatMulEinsumTiling::PostTiling()
{
    PpMatmulTilingData tilingData{};
    size_t tilingDataSize = sizeof(PpMatmulTilingData);
    tilingData.batch = ppMatmulDefaultTilingData_.opShape.batchSize;
    tilingData.m = ppMatmulDefaultTilingData_.opShape.m;
    tilingData.k = ppMatmulDefaultTilingData_.opShape.k;
    tilingData.n = ppMatmulDefaultTilingData_.opShape.n;
    tilingData.m0 = ppMatmulDefaultTilingData_.opShape.m0;
    tilingData.k0 = ppMatmulDefaultTilingData_.opShape.k0;
    tilingData.n0 = ppMatmulDefaultTilingData_.opShape.n0;
    tilingData.mLoop = ppMatmulDefaultTilingData_.mLoop;
    tilingData.kLoop = ppMatmulDefaultTilingData_.kLoop;
    tilingData.nLoop = ppMatmulDefaultTilingData_.nLoop;
    tilingData.coreLoop = ppMatmulDefaultTilingData_.coreLoop;
    tilingData.swizzleCount = ppMatmulDefaultTilingData_.swizzleCount;
    tilingData.tilingKey = ppMatmulDefaultTilingData_.tilingKey;
    tilingData.blockDim = ppMatmulDefaultTilingData_.blockDim;
    tilingData.swizzleDirect = ppMatmulDefaultTilingData_.swizzleDirect;
    tilingData.splitk = ppMatmulDefaultTilingData_.splitk;
    tilingData.enShuffleK = static_cast<uint32_t>(!GetCloseKShiftFlag(context_));

    OP_TILING_CHECK(context_ == nullptr, CUBE_INNER_ERR_REPORT("TransposeBatchMatMulEinsum", "context is null"),
                    return ge::GRAPH_FAILED);
    size_t sysWorkspaceSize = static_cast<size_t>(24 * 1024 * 1024); // 24M same as ppmatmul tiling
    size_t* currentWorkSpace = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(currentWorkSpace == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "GetWorkspaceSizes(1) returned nullptr"),
                    return ge::GRAPH_FAILED);
    currentWorkSpace[0] = sysWorkspaceSize;

    gert::TilingData* rawTilingData = context_->GetRawTilingData();
    OP_TILING_CHECK(rawTilingData == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "GetRawTilingData returned nullptr"),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), static_cast<void*>(&tilingData),
                           tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d, requiredBytes=%zu, availableBytes=%zu", ret,
                tilingDataSize, rawTilingData->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(tilingDataSize);
    context_->SetTilingKey(ppMatmulDefaultTilingData_.tilingKey);
    context_->SetBlockDim(ppMatmulDefaultTilingData_.blockDim);
    return ge::GRAPH_SUCCESS;
}
} // namespace transpose_batch_mat_mul
} // namespace optiling
