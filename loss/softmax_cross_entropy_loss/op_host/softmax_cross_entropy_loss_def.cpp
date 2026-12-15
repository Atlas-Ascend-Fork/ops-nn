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
 * \file softmax_cross_entropy_loss_def.cpp
 * \brief SoftmaxCrossEntropyLoss算子的定义
 *
 * 分类交叉熵损失算子（兼容ONNX SoftmaxCrossEntropyLoss，op_proto见nn_norm_ops.h:2232）：
 * 对scores做数值稳定的log_softmax后按labels收取负对数概率，支持weights每类加权、
 * ignore_index样本掩蔽与none/sum/mean三种归约；双输出loss + log_prop（log概率）。
 * kernel由PyPTO DSL（op_kernel/softmax_cross_entropy_loss.py）编写。
 */
#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief SoftmaxCrossEntropyLoss算子类定义
 *
 * 类型组合（各输入/输出的DataType列表按下标一一对应，共6组）：
 *   scores/weights/loss/log_prop: FLOAT16/FLOAT16/FLOAT/FLOAT/BF16/BF16
 *   labels:                       INT32/INT64/INT32/INT64/INT32/INT64
 * 支持的格式: ND（最后一维为类别维C，高位维度由kernel侧展平为N）
 */
class SoftmaxCrossEntropyLoss : public OpDef {
public:
    explicit SoftmaxCrossEntropyLoss(const char* name) : OpDef(name)
    {
        // 输入scores：未归一化logits，最后一维为类别维C
        this->Input("scores")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // 输入labels：类别索引，取值[0, C)或等于ignore_index
        this->Input("labels")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // 可选输入weights：每类权重[C]，dtype与scores一致
        this->Input("weights")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // 输出loss：reduction="none"时逐样本（同labels形状），否则为1元素标量
        this->Output("loss")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // 输出log_prop：log_softmax(scores)，与scores同形同dtype，恒物化
        this->Output("log_prop")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 属性：ignore_index（被掩蔽的标签值，op_proto默认0）、reduction（none/sum/mean，默认mean）
        this->Attr("ignore_index").AttrType(OPTIONAL).Int(0);
        this->Attr("reduction").AttrType(OPTIONAL).String("mean");

        // AI Core编译配置
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            // opFile.value必须与PyPTO kernel文件名(op_kernel/softmax_cross_entropy_loss.py)、
            // enable_pypto_kernel(softmax_cross_entropy_loss)以及@pl.jit函数名保持一致
            .ExtendCfgInfo("opFile.value", "softmax_cross_entropy_loss")
            // PyPTO算子以离线预编译二进制交付，禁用静态/动态JIT编译回退路径
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        // 仅注册ascend950（PyPTO kernel显式指定arch=a5，与DAV_3510匹配）
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};
OP_ADD(SoftmaxCrossEntropyLoss); // 注册算子到算子信息库
} // namespace ops
