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
 * \file bn_training_reduce_grad_def.cpp
 * \brief BNTrainingReduceGrad op def (ascend950/ascend960 vendor 注册)
 *        built-in proto 已有完整定义（op_graph/bn_training_reduce_grad_proto.h 逐字照抄 canndev）：
 *          grads/x fp16/fp32/bf16；diff_scale/diff_offset/scale/batch_mean/batch_variance 恒 fp32
 *          （910b TBE para_check 契约）；epsilon 为 OPTIONAL float 属性（默认 0.0001，与 proto 一致）；
 *          y 同 grads
 *        格式：数据张量 grads/x/y 支持 ND 与 NCHW（物理存储相同，对齐前向 bn_training_update/gn_training_update），
 *        统计量（diff_scale/diff_offset/scale/batch_mean/batch_variance）恒 ND（dim0=N、dim1=C、后导维为归一化轴
 * R，统计量 [C]）
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
class BNTrainingReduceGrad : public OpDef {
public:
    explicit BNTrainingReduceGrad(const char* name) : OpDef(name)
    {
        // 共享注册面:grads/x/y 三路 dtype,统计量恒 fp32。数据张量支持 ND 与 NCHW（两者同为
        // 连续排布标签、存储物理相同,对齐前向 bn_training_update/gn_training_update）;统计量恒 ND。
        const std::vector<ge::DataType> xDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
                                                   ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
        const std::vector<ge::DataType> f32Dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                                     ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::Format> dataFormats = {ge::FORMAT_ND,   ge::FORMAT_ND,   ge::FORMAT_ND,
                                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW};
        const std::vector<ge::Format> ndFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                   ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("grads").ParamType(REQUIRED).DataType(xDtypes).Format(dataFormats).UnknownShapeFormat(dataFormats);
        this->Input("x").ParamType(REQUIRED).DataType(xDtypes).Format(dataFormats).UnknownShapeFormat(dataFormats);
        this->Input("diff_scale")
            .ParamType(REQUIRED)
            .DataType(f32Dtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats);
        this->Input("diff_offset")
            .ParamType(REQUIRED)
            .DataType(f32Dtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats);
        this->Input("scale").ParamType(REQUIRED).DataType(f32Dtypes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("batch_mean")
            .ParamType(REQUIRED)
            .DataType(f32Dtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats);
        this->Input("batch_variance")
            .ParamType(REQUIRED)
            .DataType(f32Dtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats);
        this->Output("y").ParamType(REQUIRED).DataType(xDtypes).Format(dataFormats).UnknownShapeFormat(dataFormats);

        this->Attr("epsilon").AttrType(OPTIONAL).Float(0.0001);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "bn_training_reduce_grad");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};

OP_ADD(BNTrainingReduceGrad);
} // namespace ops
