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
 * \file dynamic_block_mx_quant_struct.h
 * \brief
 */

#ifndef _DYNAMIC_BLOCK_MX_QUANT_STRUCT_H_
#define _DYNAMIC_BLOCK_MX_QUANT_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_SCALE_ALG_0 0
#define TPL_SCALE_ALG_1 1
#define TPL_SCALE_ALG_2 2

#define TPL_RINT 4
#define TPL_ROUND 0
#define TPL_FLOOR 1

namespace DynamicBlockMxQuantOp {
// tilingKey 按各参数在 DECL 列表里的下标编码（scaleAlg 占 3bit）。
// scaleAlg 列表按数值顺序 {0,1,2}：
//   alg=0 → key = roundModeIdx + 0  = 0/1/2
//   alg=1 → key = roundModeIdx + 8  = 8/9/10
//   alg=2 → key = roundModeIdx + 16 = 16/17/18
ASCENDC_TPL_ARGS_DECL(DynamicBlockMxQuant,
                      ASCENDC_TPL_UINT_DECL(roundMode, 3, ASCENDC_TPL_UI_LIST, TPL_RINT, TPL_ROUND, TPL_FLOOR),
                      ASCENDC_TPL_UINT_DECL(scaleAlg, 2, ASCENDC_TPL_UI_LIST, TPL_SCALE_ALG_0, TPL_SCALE_ALG_1,
                                            TPL_SCALE_ALG_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(roundMode, ASCENDC_TPL_UI_LIST, TPL_RINT, TPL_ROUND, TPL_FLOOR),
    ASCENDC_TPL_UINT_SEL(scaleAlg, ASCENDC_TPL_UI_LIST, TPL_SCALE_ALG_0, TPL_SCALE_ALG_1, TPL_SCALE_ALG_2)));

} // namespace DynamicBlockMxQuantOp

#endif // _DYNAMIC_BLOCK_MX_QUANT_STRUCT_H_
