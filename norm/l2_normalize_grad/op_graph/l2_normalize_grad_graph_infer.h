/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef L2_NORMALIZE_GRAD_GRAPH_INFER_H
#define L2_NORMALIZE_GRAD_GRAPH_INFER_H

#include "exe_graph/runtime/infer_datatype_context.h"
#include "graph/types.h"

namespace ops {
ge::graphStatus InferDataType4L2NormalizeGrad(gert::InferDataTypeContext* context);
}
#endif
