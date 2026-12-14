/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COMMON_OP_GRAPH_FUSION_PASS_TF_MERGE_WEIGHT_QUANT_WEAK_IMPORT_H_
#define COMMON_OP_GRAPH_FUSION_PASS_TF_MERGE_WEIGHT_QUANT_WEAK_IMPORT_H_

// Weakly import the public TensorDesc origin-dtype methods so a GE runtime without them can still
// load this plugin: the version macro in the pass compiles the calls out against old headers, and
// these weak references resolve to null on old runtimes (null-checked in SetTensorOriginDtype).
// Declared here instead of the pass source per the coding rule: external interfaces are
// referenced through headers, the mechanism equals the fixpipe report utils weak mirror.
namespace ops {
namespace tf_merge_weight_quant_public_api {
extern void GetOriginDataType() __asm__("_ZNK2ge10TensorDesc17GetOriginDataTypeEv") __attribute__((weak));
extern void SetOriginDataType() __asm__("_ZN2ge10TensorDesc17SetOriginDataTypeENS_8DataTypeE") __attribute__((weak));
} // namespace tf_merge_weight_quant_public_api
} // namespace ops

#endif // COMMON_OP_GRAPH_FUSION_PASS_TF_MERGE_WEIGHT_QUANT_WEAK_IMPORT_H_
