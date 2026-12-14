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
 * \file swi_glu_quant_attr_defaults.h
 * \brief SwiGluQuant V2 可选属性默认值（def / infershape / tiling 共享）
 *
 * 必须与 op_graph/swi_glu_quant_proto.h 中的声明保持一致：
 *   .ATTR(group_list_type, Int, 0)
 *   .ATTR(dst_type, Int, DT_INT8)
 */

#ifndef SWI_GLU_QUANT_ATTR_DEFAULTS_H
#define SWI_GLU_QUANT_ATTR_DEFAULTS_H

#include <cstdint>

#include "graph/types.h"

namespace swi_glu_quant {
constexpr int64_t DEFAULT_GROUP_LIST_TYPE = 0;
constexpr ge::DataType DEFAULT_DST_TYPE = ge::DT_INT8;
} // namespace swi_glu_quant

#endif // SWI_GLU_QUANT_ATTR_DEFAULTS_H
