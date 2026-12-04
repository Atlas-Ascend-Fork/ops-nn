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
 * \file situ_glu_group_def.cpp
 * \brief OpDef registration for SituGluGroup (x/weight/group_index -> y, Ascend 950/960).
 */
#include <register/op_def_registry.h>
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
constexpr float DEFAULT_BETA = 1.0;
constexpr float DEFAULT_LINEAR_BETA = 0.0;

static const std::vector<ge::DataType> xDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
static const std::vector<ge::DataType> weightDtype = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
static const std::vector<ge::DataType> groupIndexDtype = {ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
static const std::vector<ge::Format> ndFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
static const std::vector<ge::Format> ndUnknownFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

class SituGluGroup : public OpDef {
public:
    explicit SituGluGroup(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(xDtype)
            .Format(ndFormat)
            .UnknownShapeFormat(ndUnknownFormat)
            .AutoContiguous();
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType(weightDtype)
            .Format(ndFormat)
            .UnknownShapeFormat(ndUnknownFormat)
            .AutoContiguous();
        this->Input("group_index")
            .ParamType(OPTIONAL)
            .DataType(groupIndexDtype)
            .Format(ndFormat)
            .UnknownShapeFormat(ndUnknownFormat)
            .AutoContiguous();
        this->Output("y").ParamType(REQUIRED).DataType(xDtype).Format(ndFormat).UnknownShapeFormat(ndUnknownFormat);
        this->Attr("dim").AttrType(OPTIONAL).Int(-1);
        this->Attr("beta").AttrType(OPTIONAL).Float(DEFAULT_BETA);
        this->Attr("linear_beta").AttrType(OPTIONAL).Float(DEFAULT_LINEAR_BETA);
        this->Attr("activate_left").AttrType(OPTIONAL).Bool(true);
        // group_list_type: 0=cumsum mode (each element is a cumulative end offset),
        // 1=count mode (each element is a per-group row count). Default 0.
        this->Attr("group_list_type").AttrType(OPTIONAL).Int(0);

        OpAICoreConfig arch35Config;
        arch35Config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, arch35Config);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, arch35Config);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, arch35Config);
    }
};
OP_ADD(SituGluGroup);
} // namespace ops
