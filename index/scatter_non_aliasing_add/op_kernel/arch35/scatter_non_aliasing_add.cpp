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
 * \file scatter_non_aliasing_add.cpp
 * \brief scatter_non_aliasing_add
 */

#include "scatter_non_aliasing_add_simt.h"
#include "scatter_non_aliasing_add_simd.h"
#include "scatter_non_aliasing_add_common.h"
#include "scatter_non_aliasing_add_simt_sort.h"
#include "scatter_non_aliasing_add_struct.h"
#if __NPU_ARCH__ == 3510
#include "scatter_non_aliasing_add_small_slice.h"
#endif

using namespace ScatterNonAliasingAdd;

#define TILING_KEY_FP32_NOT_EXCEED_UINT32 100
#define TILING_KEY_FP16_NOT_EXCEED_UINT32 101
#define TILING_KEY_INT32_NOT_EXCEED_UINT32 103
#define TILING_KEY_FP32_EXCEED_UINT32 200
#define TILING_KEY_FP16_EXCEED_UINT32 201
#define TILING_KEY_INT32_EXCEED_UINT32 203

__aicore__ inline void fp32VarUnderUint32ScatterNonAliasingAddTemplate(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
    const ScatterNonAliasingAddRegBaseTilingData& tilingData, TPipe& pipe)
{
    if (tilingData.isSimdNonDeterminstic == 1) {
        if (tilingData.indiceCastMode == CAST_0) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_1) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, int16_t, CAST_1> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_2) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, int32_t, CAST_2> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_3) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, int16_t, CAST_3> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_4) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, uint8_t, CAST_4> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_5) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, uint8_t, CAST_5> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    } else {
        if (tilingData.isSort == 1) {
            if (tilingData.indiceCastMode == CAST_0) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint32_t, DTYPE_INDICES, CAST_0> op(tilingData,
                                                                                                        pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_1) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint32_t, int16_t, CAST_1> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_2) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint32_t, int32_t, CAST_2> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_3) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint32_t, int16_t, CAST_3> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_4) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint32_t, uint8_t, CAST_4> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_5) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint32_t, uint8_t, CAST_5> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            }
        } else {
            ScatterNonAliasingAddSimt<float, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    }
}

__aicore__ inline void fp32VarBeyondUint32ScatterNonAliasingAddTemplate(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
    const ScatterNonAliasingAddRegBaseTilingData& tilingData, TPipe& pipe)
{
    if (tilingData.isSimdNonDeterminstic == 1) {
        if (tilingData.indiceCastMode == CAST_0) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_1) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, int16_t, CAST_1> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_2) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, int32_t, CAST_2> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_3) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, int16_t, CAST_3> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_4) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, uint8_t, CAST_4> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_5) {
            ScatterNonAliasingAddSimd<float, DTYPE_INDICES, uint8_t, CAST_5> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    } else {
        if (tilingData.isSort == 1) {
            if (tilingData.indiceCastMode == CAST_0) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint64_t, DTYPE_INDICES, CAST_0> op(tilingData,
                                                                                                        pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_1) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint64_t, int16_t, CAST_1> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_2) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint64_t, int32_t, CAST_2> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_3) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint64_t, int16_t, CAST_3> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_4) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint64_t, uint8_t, CAST_4> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_5) {
                ScatterNonAliasingAddSimtSort<float, DTYPE_INDICES, uint64_t, uint8_t, CAST_5> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            }
        } else {
            ScatterNonAliasingAddSimt<float, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    }
}

__aicore__ inline void fp16VarUnderUint32ScatterNonAliasingAddTemplate(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
    const ScatterNonAliasingAddRegBaseTilingData& tilingData, TPipe& pipe)
{
    if (tilingData.isSimdNonDeterminstic == 1) {
        if (tilingData.indiceCastMode == CAST_0) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_1) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, int16_t, CAST_1> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_2) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, int32_t, CAST_2> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_3) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, int16_t, CAST_3> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_4) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, uint8_t, CAST_4> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_5) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, uint8_t, CAST_5> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    } else {
        if (tilingData.isSort == 1) {
            if (tilingData.indiceCastMode == CAST_0) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint32_t, DTYPE_INDICES, CAST_0> op(tilingData,
                                                                                                       pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_1) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint32_t, int16_t, CAST_1> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_2) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint32_t, int32_t, CAST_2> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_3) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint32_t, int16_t, CAST_3> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_4) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint32_t, uint8_t, CAST_4> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_5) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint32_t, uint8_t, CAST_5> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            }
        } else {
            ScatterNonAliasingAddSimt<half, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    }
}

__aicore__ inline void fp16VarBeyondUint32ScatterNonAliasingAddTemplate(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
    const ScatterNonAliasingAddRegBaseTilingData& tilingData, TPipe& pipe)
{
    if (tilingData.isSimdNonDeterminstic == 1) {
        if (tilingData.indiceCastMode == CAST_0) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_1) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, int16_t, CAST_1> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_2) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, int32_t, CAST_2> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_3) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, int16_t, CAST_3> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_4) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, uint8_t, CAST_4> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_5) {
            ScatterNonAliasingAddSimd<half, DTYPE_INDICES, uint8_t, CAST_5> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    } else {
        if (tilingData.isSort == 1) {
            if (tilingData.indiceCastMode == CAST_0) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint64_t, DTYPE_INDICES, CAST_0> op(tilingData,
                                                                                                       pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_1) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint64_t, int16_t, CAST_1> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_2) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint64_t, int32_t, CAST_2> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_3) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint64_t, int16_t, CAST_3> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_4) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint64_t, uint8_t, CAST_4> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_5) {
                ScatterNonAliasingAddSimtSort<half, DTYPE_INDICES, uint64_t, uint8_t, CAST_5> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            }
        } else {
            ScatterNonAliasingAddSimt<half, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    }
}

__aicore__ inline void int32VarUnderUint32ScatterNonAliasingAddTemplate(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
    const ScatterNonAliasingAddRegBaseTilingData& tilingData, TPipe& pipe)
{
    if (tilingData.isSimdNonDeterminstic == 1) {
        if (tilingData.indiceCastMode == CAST_0) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_1) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, int16_t, CAST_1> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_2) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, int32_t, CAST_2> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_3) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, int16_t, CAST_3> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_4) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, uint8_t, CAST_4> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_5) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, uint8_t, CAST_5> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    } else {
        if (tilingData.isSort == 1) {
            if (tilingData.indiceCastMode == CAST_0) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint32_t, DTYPE_INDICES, CAST_0> op(tilingData,
                                                                                                          pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_1) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint32_t, int16_t, CAST_1> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_2) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint32_t, int32_t, CAST_2> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_3) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint32_t, int16_t, CAST_3> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_4) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint32_t, uint8_t, CAST_4> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_5) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint32_t, uint8_t, CAST_5> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            }
        } else {
            ScatterNonAliasingAddSimt<int32_t, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    }
}

__aicore__ inline void int32VarBeyondUint32ScatterNonAliasingAddTemplate(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
    const ScatterNonAliasingAddRegBaseTilingData& tilingData, TPipe& pipe)
{
    if (tilingData.isSimdNonDeterminstic == 1) {
        if (tilingData.indiceCastMode == CAST_0) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_1) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, int16_t, CAST_1> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_2) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, int32_t, CAST_2> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_3) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, int16_t, CAST_3> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_4) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, uint8_t, CAST_4> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        } else if (tilingData.indiceCastMode == CAST_5) {
            ScatterNonAliasingAddSimd<int32_t, DTYPE_INDICES, uint8_t, CAST_5> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    } else {
        if (tilingData.isSort == 1) {
            if (tilingData.indiceCastMode == CAST_0) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint64_t, DTYPE_INDICES, CAST_0> op(tilingData,
                                                                                                          pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_1) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint64_t, int16_t, CAST_1> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_2) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint64_t, int32_t, CAST_2> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_3) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint64_t, int16_t, CAST_3> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_4) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint64_t, uint8_t, CAST_4> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            } else if (tilingData.indiceCastMode == CAST_5) {
                ScatterNonAliasingAddSimtSort<int32_t, DTYPE_INDICES, uint64_t, uint8_t, CAST_5> op(tilingData, pipe);
                op.Init(x, indices, updates, y, workspace);
                op.Process();
            }
        } else {
            ScatterNonAliasingAddSimt<int32_t, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(x, indices, updates, y, workspace);
            op.Process();
        }
    }
}

namespace {
/* The scatter paths inherited from ScatterNdAdd are all in-place: they assume the
 * output buffer already holds the initial value (var aliases y).  ScatterNonAliasingAdd
 * requires y = copy(x) first, so we copy the whole x into y before dispatch.
 * The copy is done with GM -> UB -> GM by every launched block and is followed by a
 * cross-core AscendC::SyncAll() so that no scatter write can race with the copy. */
constexpr uint32_t SCATTER_NAA_COPY_UB_BYTES = 32U * 1024U;
} // namespace

template <typename T>
__aicore__ inline void ScatterNonAliasingAddCopyXToY(GM_ADDR x, GM_ADDR y,
                                                     const ScatterNonAliasingAddRegBaseTilingData& tilingData,
                                                     TPipe& pipe)
{
    constexpr uint64_t MAX_I64 = static_cast<uint64_t>(0x7fffffffffffffffULL);
    uint64_t totalElements = tilingData.totalVarElements;
    if (totalElements == 0 || totalElements > MAX_I64) {
        return;
    }
    int64_t total = static_cast<int64_t>(totalElements);
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockNum <= 0 || blockIdx < 0 || blockIdx >= blockNum) {
        return;
    }
    // 32B-aligned per-block split so each block's GM offsets are block aligned.
    constexpr int64_t ALIGN_ELEMS = static_cast<int64_t>(32 / sizeof(T));
    int64_t perBlock = total / blockNum + (total % blockNum != 0 ? 1 : 0);
    if (static_cast<uint64_t>(perBlock) >
        (MAX_I64 / static_cast<uint64_t>(ALIGN_ELEMS)) * static_cast<uint64_t>(ALIGN_ELEMS)) {
        return;
    }
    perBlock = ((perBlock + ALIGN_ELEMS - 1) / ALIGN_ELEMS) * ALIGN_ELEMS;
    if (blockIdx != 0 && static_cast<uint64_t>(perBlock) > MAX_I64 / static_cast<uint64_t>(blockIdx)) {
        return;
    }
    int64_t start = blockIdx * perBlock;
    if (start >= total) {
        return;
    }
    int64_t remaining = total - start;
    int64_t end = perBlock > remaining ? total : start + perBlock;

    constexpr int64_t CAP_ELEMS = static_cast<int64_t>(SCATTER_NAA_COPY_UB_BYTES / sizeof(T));
    TBuf<TPosition::VECCALC> copyBuf;
    pipe.InitBuffer(copyBuf, SCATTER_NAA_COPY_UB_BYTES);
    LocalTensor<T> ubLocal = copyBuf.Get<T>();
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer((__gm__ T*)x, total);
    yGm.SetGlobalBuffer((__gm__ T*)y, total);

    for (int64_t off = start; off < end;) {
        int64_t len = end - off;
        if (len > CAP_ELEMS) {
            len = CAP_ELEMS;
        }
        DataCopyExtParams copyInParams{static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(T)),
                                       static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPadExtParams<T> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
        DataCopyPad(ubLocal, xGm[off], copyInParams, padParams);
        event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
        WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);

        DataCopyExtParams copyOutParams{static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(T)),
                                        static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPad(yGm[off], ubLocal, copyOutParams);
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        off += len;
    }
}

extern "C" __global__ __aicore__ void scatter_non_aliasing_add(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
                                                               GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(ScatterNonAliasingAddRegBaseTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#if __NPU_ARCH__ == 3510
    if (tilingData.smallSliceMode == 1) {
        if constexpr (IsSameType<DTYPE_X, float>::value || IsSameType<DTYPE_X, half>::value ||
                      IsSameType<DTYPE_X, int32_t>::value) {
            RunScatterNonAliasingAddSmallSlice<DTYPE_X, DTYPE_INDICES>(x, indices, updates, y, userWS, tilingData,
                                                                       pipe);
            return;
        }
    }
#endif

    // non-aliasing semantics: y = copy(x) before any scatter-add update.
    // All launched blocks participate, then SyncAll guarantees the copy is visible
    // before the scatter stage starts on any core.
    ScatterNonAliasingAddCopyXToY<DTYPE_X>(x, y, tilingData, pipe);
    AscendC::SyncAll();
    pipe.Reset();

    if (TILING_KEY_IS(TILING_KEY_FP32_NOT_EXCEED_UINT32)) {
        fp32VarUnderUint32ScatterNonAliasingAddTemplate(x, indices, updates, y, workspace, tilingData, pipe);
    } else if (TILING_KEY_IS(TILING_KEY_FP16_NOT_EXCEED_UINT32)) {
        fp16VarUnderUint32ScatterNonAliasingAddTemplate(x, indices, updates, y, workspace, tilingData, pipe);
    } else if (TILING_KEY_IS(TILING_KEY_INT32_NOT_EXCEED_UINT32)) {
        int32VarUnderUint32ScatterNonAliasingAddTemplate(x, indices, updates, y, workspace, tilingData, pipe);
    } else if (TILING_KEY_IS(TILING_KEY_FP32_EXCEED_UINT32)) {
        fp32VarBeyondUint32ScatterNonAliasingAddTemplate(x, indices, updates, y, workspace, tilingData, pipe);
    } else if (TILING_KEY_IS(TILING_KEY_FP16_EXCEED_UINT32)) {
        fp16VarBeyondUint32ScatterNonAliasingAddTemplate(x, indices, updates, y, workspace, tilingData, pipe);
    } else if (TILING_KEY_IS(TILING_KEY_INT32_EXCEED_UINT32)) {
        int32VarBeyondUint32ScatterNonAliasingAddTemplate(x, indices, updates, y, workspace, tilingData, pipe);
    }
}
