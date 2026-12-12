/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef COMMON_OP_GRAPH_FUSION_PASS_TF_TAG_NO_CONST_FOLDING_FUSION_PASS_H_
#define COMMON_OP_GRAPH_FUSION_PASS_TF_TAG_NO_CONST_FOLDING_FUSION_PASS_H_

#include <map>
#include <string>
#include <vector>

#include "ge/fusion/pass/fusion_base_pass.h"
#if __has_include("ge_common/ge_common_api_types.h")
#include "ge_common/ge_common_api_types.h"
#else
#include "ge_common/ge_api_types.h"
#endif
#include "graph/graph.h"
#include "register/register_custom_pass.h"

namespace ops {
/*!
 * \brief tf tag no constant folding fusion pass
 * before the constant folding stage, match the quant subgraph around the cube ops and tag the
 * matched nodes with no_need_constant_folding=true, so the const-input quant ops (Sub /
 * AscendWeightQuant / Pad / AscendQuant ...) survive the constant folding and the later quant
 * fusion passes can still match them. The graph structure is never changed, only the attr is set.
 */
class __attribute__((visibility("default"))) TfTagNoConstFoldingFusionPass : public ge::fusion::FusionBasePass {
public:
    TfTagNoConstFoldingFusionPass() = default;
    ~TfTagNoConstFoldingFusionPass() override = default;
    TfTagNoConstFoldingFusionPass(const TfTagNoConstFoldingFusionPass&) = delete;
    TfTagNoConstFoldingFusionPass& operator=(const TfTagNoConstFoldingFusionPass&) = delete;
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;
};
} // namespace ops

#endif // COMMON_OP_GRAPH_FUSION_PASS_TF_TAG_NO_CONST_FOLDING_FUSION_PASS_H_
