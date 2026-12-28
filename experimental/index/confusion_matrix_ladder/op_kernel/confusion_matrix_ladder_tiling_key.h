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
 * \file confusion_matrix_ladder_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __CONFUSIONMATRIXLADDER_TILING_KEY_H__
#define __CONFUSIONMATRIXLADDER_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_0 0
#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_1 1
#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_2 2
#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_3 3
#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_4 4
#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_5 5
#define CONFUSIONMATRIXLADDER_TPL_SCH_MODE_6 6

ASCENDC_TPL_ARGS_DECL(ConfusionMatrixLadder,
                      ASCENDC_TPL_UINT_DECL(schMode, 3, ASCENDC_TPL_UI_LIST, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_0,
                                            CONFUSIONMATRIXLADDER_TPL_SCH_MODE_1, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_2,
                                            CONFUSIONMATRIXLADDER_TPL_SCH_MODE_3, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_4,
                                            CONFUSIONMATRIXLADDER_TPL_SCH_MODE_5,
                                            CONFUSIONMATRIXLADDER_TPL_SCH_MODE_6));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    schMode, ASCENDC_TPL_UI_LIST, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_0, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_1,
    CONFUSIONMATRIXLADDER_TPL_SCH_MODE_2, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_3, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_4,
    CONFUSIONMATRIXLADDER_TPL_SCH_MODE_5, CONFUSIONMATRIXLADDER_TPL_SCH_MODE_6)));

#endif
