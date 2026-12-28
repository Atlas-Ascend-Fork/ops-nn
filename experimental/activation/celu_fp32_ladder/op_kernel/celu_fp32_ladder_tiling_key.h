/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_fp32_ladder_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef CELUFP32LADDER_TILING_KEY_H
#define CELUFP32LADDER_TILING_KEY_H
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"
constexpr uint32_t CELUFP32LADDER_TPL_SINGLE_BUFFER = 1;
constexpr uint32_t CELUFP32LADDER_TPL_DOUBLE_BUFFER = 5;
ASCENDC_TPL_ARGS_DECL(CeluFp32Ladder, ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST, 1, 5));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 1, 5)));
#endif
