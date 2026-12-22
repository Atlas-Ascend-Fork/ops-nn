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
 * \file l2_normalize_grad_def.cpp
 * \brief L2NormalizeGrad op definition (arch35-only / Ascend950).
 *
 * Prototype identical to the ascend910b baseline (x, y, dy) -> dx, attrs dim (ListInt) / eps (Float),
 * dtypes {float32, float16} (no bf16, following ascend910b check_dtype). No prototype diff vs ascend910b, so no
 * soc isolation: a single ascend950 AICore config is added; the kernel is isolated via
 * op_kernel/arch35 + add_kernel_sources(... ascend950).
 */
#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
static const std::vector<ge::DataType> dataType = {ge::DT_FLOAT, ge::DT_FLOAT16};
static const std::vector<ge::Format> dataFormat = {ge::FORMAT_ND, ge::FORMAT_ND};

class L2NormalizeGrad : public OpDef {
public:
    explicit L2NormalizeGrad(const char* name) : OpDef(name)
    {
        // AutoContiguous：kernel 按连续 ND 布局读写，非连续 view 由框架物化为连续缓冲（与 l2_normalize 一致）。
        this->Input("x").ParamType(REQUIRED).DataType(dataType).Format(dataFormat).AutoContiguous();
        this->Input("y").ParamType(REQUIRED).DataType(dataType).Format(dataFormat).AutoContiguous();
        this->Input("dy").ParamType(REQUIRED).DataType(dataType).Format(dataFormat).AutoContiguous();
        this->Output("dx").ParamType(REQUIRED).DataType(dataType).Format(dataFormat).AutoContiguous();
        this->Attr("dim").AttrType(OPTIONAL).ListInt({});
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-4f);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .PrecisionReduceFlag(false);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};

OP_ADD(L2NormalizeGrad);
} // namespace ops
