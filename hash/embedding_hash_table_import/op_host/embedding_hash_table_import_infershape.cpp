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
 * \file embedding_hash_table_import_infershape.cpp
 * \brief embedding_hash_table_import infer
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_templates_registry.h"

using namespace ge;
namespace ops {
// ------------------- HashTableImport ops START---------------------
static constexpr int64_t TABLE_HANDLES_IDX = 0;
static constexpr int64_t EMBEDDING_DIMS_IDX = 1;
static constexpr int64_t BUCKET_SIZES_IDX = 2;
static constexpr int64_t KEYS_IDX = 3;
static constexpr int64_t COUNTERS_IDX = 4;
static constexpr int64_t FILTER_FLAGS_IDX = 5;
static constexpr int64_t VALUES_IDX = 6;

static constexpr int64_t INPUT_NODE_NUM = 7;

ge::graphStatus Infershape4EmbeddingHashTableImport(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do EmbeddingHashTableImportInfershape.");

    // 获取输入值shape
    const gert::Shape* tableHandleShape = context->GetRequiredInputShape(TABLE_HANDLES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tableHandleShape);

    OP_CHECK_IF(tableHandleShape->GetDimNum() > 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "table_handles",
                                             std::to_string(tableHandleShape->GetDimNum()).c_str(), "1D"),
                return ge::GRAPH_FAILED);

    const gert::Shape* embeddingDimShape = context->GetRequiredInputShape(EMBEDDING_DIMS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, embeddingDimShape);
    auto embeddingDimCount = embeddingDimShape->GetShapeSize();

    const gert::Shape* bucketSizeShape = context->GetRequiredInputShape(BUCKET_SIZES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, bucketSizeShape);
    auto bucketSizeCount = bucketSizeShape->GetShapeSize();

    // table_handles 每表一个句柄，元素数必须等于表数，否则 kernel 按表数读取时越界
    const int64_t tableHandleCount = tableHandleShape->GetShapeSize();
    OP_CHECK_IF(tableHandleCount >= 0 && embeddingDimCount >= 0 && tableHandleCount != embeddingDimCount,
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    context->GetNodeName(), "table_handles, embedding_dims",
                    (std::to_string(tableHandleCount) + " and " + std::to_string(embeddingDimCount)).c_str(),
                    "The shape size of table_handles must be equal to the shape size of embedding_dims"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(embeddingDimCount != bucketSizeCount,
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    context->GetNodeName(), "embedding_dims and bucket_sizes",
                    (std::to_string(embeddingDimCount) + " and " + std::to_string(bucketSizeCount)).c_str(),
                    "The shape sizes of embedding_dims and bucket_sizes must be the same"),
                return ge::GRAPH_FAILED);

    // 获取动态输入值shape
    const auto keysInfo = context->GetIrInputInstanceInfo(KEYS_IDX);
    const auto countersInfo = context->GetIrInputInstanceInfo(COUNTERS_IDX);
    const auto filterFlagsInfo = context->GetIrInputInstanceInfo(FILTER_FLAGS_IDX);
    const auto valuesInfo = context->GetIrInputInstanceInfo(VALUES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, keysInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, countersInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, filterFlagsInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, valuesInfo);

    // 列表 instanceNum 必须两两相等且等于表数；未知 shape 跳过表数比对
    const uint32_t keysInstanceNum = keysInfo->GetInstanceNum();
    OP_CHECK_IF(
        countersInfo->GetInstanceNum() != keysInstanceNum || filterFlagsInfo->GetInstanceNum() != keysInstanceNum ||
            valuesInfo->GetInstanceNum() != keysInstanceNum ||
            (embeddingDimCount >= 0 && static_cast<int64_t>(keysInstanceNum) != embeddingDimCount),
        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
            context->GetNodeName(), "keys, counters, filter_flags, values",
            (std::to_string(keysInstanceNum) + ", " + std::to_string(countersInfo->GetInstanceNum()) + ", " +
             std::to_string(filterFlagsInfo->GetInstanceNum()) + ", " + std::to_string(valuesInfo->GetInstanceNum()))
                .c_str(),
            "The instance nums of keys, counters, filter_flags and values must be the same and equal to the "
            "shape size of embedding_dims"),
        return ge::GRAPH_FAILED);

    for (uint32_t i = 0; i < keysInstanceNum; i++) {
        auto keysShape = context->GetDynamicInputShape(KEYS_IDX, i);
        OP_CHECK_IF(keysShape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "keys",
                                                             "The shape of dynamic input keys is unavailable"),
                    return ge::GRAPH_FAILED);
        auto countersShape = context->GetDynamicInputShape(COUNTERS_IDX, i);
        OP_CHECK_IF(countersShape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "counters",
                                                             "The shape of dynamic input counters is unavailable"),
                    return ge::GRAPH_FAILED);
        auto filterFlagsShape = context->GetDynamicInputShape(FILTER_FLAGS_IDX, i);
        OP_CHECK_IF(filterFlagsShape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "filter_flags",
                                                             "The shape of dynamic input filter_flags is unavailable"),
                    return ge::GRAPH_FAILED);
        auto valuesShape = context->GetDynamicInputShape(VALUES_IDX, i);
        OP_CHECK_IF(valuesShape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "values",
                                                             "The shape of dynamic input values is unavailable"),
                    return ge::GRAPH_FAILED);

        int64_t keysNum = keysShape->GetShapeSize();
        // kernel 按 keys 首维取条数而 Host 按元素数校验；元素数为 0 但首维已知大于 0（如 [1,0]）时 kernel 会读越界。
        // 首维未知的动态 shape（如 [-1,0]）在此放行，由 tiling 按运行时实际形状判定
        OP_CHECK_IF(
            keysNum == 0 && keysShape->GetDim(0) > 0,
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "keys", std::to_string(keysShape->GetDim(0)).c_str(),
                                         "0 for an empty keys tensor"),
            return ge::GRAPH_FAILED);
        if (keysNum > 0) {
            int64_t countersNum = countersShape->GetShapeSize();
            OP_CHECK_IF(countersNum >= 0 && countersNum < keysNum,
                        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                            context->GetNodeName(), "keys, counters",
                            (std::to_string(keysNum) + " and " + std::to_string(countersNum)).c_str(),
                            "The shape size of each counters tensor must be greater than or equal to keys"),
                        return ge::GRAPH_FAILED);
            int64_t filterFlagsNum = filterFlagsShape->GetShapeSize();
            OP_CHECK_IF(filterFlagsNum >= 0 && filterFlagsNum < keysNum,
                        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                            context->GetNodeName(), "keys, filter_flags",
                            (std::to_string(keysNum) + " and " + std::to_string(filterFlagsNum)).c_str(),
                            "The shape size of each filter_flags tensor must be greater than or equal to keys"),
                        return ge::GRAPH_FAILED);
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do EmbeddingHashTableImportInfershape.");

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4EmbeddingHashTableImport(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do EmbeddingHashTableImportInferDataType.");
    auto computeNodeInfo = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfo);
    int64_t totalInNum = computeNodeInfo->GetIrInputsNum();
    if (!(totalInNum == INPUT_NODE_NUM)) {
        OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
            context->GetNodeName(), "inputs", std::to_string(totalInNum),
            "The number of inputs of EmbeddingHashTableImport must be " + std::to_string(INPUT_NODE_NUM));
        return GRAPH_FAILED;
    }
    auto tableHandleDtype = context->GetInputDataType(TABLE_HANDLES_IDX); // table_handle
    OP_CHECK_IF(tableHandleDtype != DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "table_handle",
                                          ge::TypeUtils::DataTypeToSerialString(tableHandleDtype).c_str(), "int64"),
                return ge::GRAPH_FAILED);

    auto embeddingDimsDtype = context->GetInputDataType(EMBEDDING_DIMS_IDX); // embedding_dims
    OP_CHECK_IF(embeddingDimsDtype != DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "embedding_dims",
                                          ge::TypeUtils::DataTypeToSerialString(embeddingDimsDtype).c_str(), "int64"),
                return ge::GRAPH_FAILED);

    auto bucketSizesDtype = context->GetInputDataType(BUCKET_SIZES_IDX); // bucket_sizes
    OP_CHECK_IF(bucketSizesDtype != DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "bucket_sizes",
                                          ge::TypeUtils::DataTypeToSerialString(bucketSizesDtype).c_str(), "int64"),
                return ge::GRAPH_FAILED);

    const auto keysInfo = context->GetIrInputInstanceInfo(KEYS_IDX); // keys
    for (uint32_t i = 0; i < keysInfo->GetInstanceNum(); i++) {
        auto keysDtype = context->GetDynamicInputDataType(KEYS_IDX, i);
        OP_CHECK_IF(keysDtype != DT_INT64,
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "keys",
                                              ge::TypeUtils::DataTypeToSerialString(keysDtype).c_str(), "int64"),
                    return ge::GRAPH_FAILED);
    }

    const auto countersInfo = context->GetIrInputInstanceInfo(COUNTERS_IDX); // counters
    for (uint32_t i = 0; i < countersInfo->GetInstanceNum(); i++) {
        auto countersDtype = context->GetDynamicInputDataType(COUNTERS_IDX, i);
        if (countersDtype != DT_UINT64) {
            std::string errMsg = "The dtype of " + std::to_string(i) +
                                 "th tensor in tensor list counters must be uint64";
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "counters",
                                                  ge::TypeUtils::DataTypeToSerialString(countersDtype).c_str(),
                                                  errMsg.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    const auto filterFlagsInfo = context->GetIrInputInstanceInfo(FILTER_FLAGS_IDX); // filter_flags
    for (uint32_t i = 0; i < filterFlagsInfo->GetInstanceNum(); i++) {
        auto filterFlagsDtype = context->GetDynamicInputDataType(FILTER_FLAGS_IDX, i);
        if (filterFlagsDtype != DT_UINT8) {
            std::string errMsg = "The dtype of " + std::to_string(i) +
                                 "th tensor in tensor list filter_flags must be uint8";
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "filter_flags",
                                                  ge::TypeUtils::DataTypeToSerialString(filterFlagsDtype).c_str(),
                                                  errMsg.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    const auto valuesInfo = context->GetIrInputInstanceInfo(VALUES_IDX); // values
    for (uint32_t i = 0; i < valuesInfo->GetInstanceNum(); i++) {
        auto valuesDtype = context->GetDynamicInputDataType(VALUES_IDX, i);
        if (valuesDtype != DT_FLOAT) {
            std::string errMsg = "The dtype of " + std::to_string(i) + "th tensor in tensor list values must be float";
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "values",
                                                  ge::TypeUtils::DataTypeToSerialString(valuesDtype).c_str(),
                                                  errMsg.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do EmbeddingHashTableImportInferDataType.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingHashTableImport)
    .InferShape(Infershape4EmbeddingHashTableImport)
    .InferDataType(InferDataType4EmbeddingHashTableImport);

// -------------------EmbeddingHashTableImport Ops END---------------------
} // namespace ops
