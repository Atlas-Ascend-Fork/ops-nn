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
 * \file fused_weight_quant_mat_mul_def.cpp
 * \brief FusedWeightQuantMatMul OpDef 注册。
 *        原型注册完整能力面（proto 层）；本文件注册已实现 dtype 组合
 *        （A16W8：x fp16 × weight int8 ND × antiquant_scale uint64 × y {fp16,int8} × bias{fp16,int32}；
 *        A16W4：x fp16 × weight int4 FRACTAL_NZ × antiquant_scale fp16 pergroup × y {fp16,int8} ×
 *        bias fp16，y int8 时附带 quant_scale uint64），独立 quant_offset 输入等待后续阶段实现时再扩展注册。
 *        y int8 为输出量化（2026-10-09 增补）：antiquant_scale 语义随 y dtype 变化——
 *        y INT8 时其 uint64 编码为"反量化 ÷ 输出量化"合并 scale（由融合 pass 常量折叠生成，
 *        与底座 wqbmm_v2 的 y=INT8 契约一致）；y FP16 时为纯反量化 scale。
 *        非对称量化（2026-10-20 增补）：y INT8 且 AscendQuant 带整数零点 offset（[-128, 127]）时，
 *        offset 编入同一 uint64 的高位（bits 37-44 值 + bit45 符号 + bit46 signed 标志，对齐老代
 *        MatmulQuantToFixpipeFusionPass 复合编码先例；对称量化高位全零不变）。
 *        仅图模式。
 *        注意：各输入的 dtype/format 列表长度必须一致（矩形，每组代表一个 dtype 组合），
 *        否则 ini 生成器会丢弃全部 dtype/format 信息导致二进制编译失败。
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
class FusedWeightQuantMatMul : public OpDef {
public:
    explicit FusedWeightQuantMatMul(const char* name) : OpDef(name)
    {
        // 属性定义与 proto（fused_weight_quant_mat_mul_proto.h）严格对齐：
        // 不注册 inner_precise（融合算子固定高精度模式，融合 pass 透传时忽略原节点该属性）
        this->Attr("transpose_x").AttrType(OPTIONAL).Bool(false);
        this->Attr("transpose_weight").AttrType(OPTIONAL).Bool(false);
        this->Attr("antiquant_group_size").AttrType(OPTIONAL).Int(0);
        this->Attr("dtype").AttrType(OPTIONAL).Int(-1);
        this->Attr("fused_op_type").AttrType(OPTIONAL).String("relu");

        OpAICoreConfig aicoreConfig;
        // 组合0/1：A16W8 y fp16 × bias fp16/int32；组合2/3：A16W8 y int8 × bias fp16/int32
        // 组合4：A16W4 y fp16（weight int4 FRACTAL_NZ · scale fp16 · offset fp16 · bias fp16）
        // 组合5：A16W4 y int8（类型同组合4，输出 INT8）
        // （bias 缺省场景由 HAS_BIAS=0 实例化覆盖）
        aicoreConfig.Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .DataTypeForBinQuery(
                {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT4, ge::DT_INT4})
            .DataTypeForBinQuery({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT4, ge::DT_INT4})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ,
                     ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ,
                                 ge::FORMAT_FRACTAL_NZ});
        aicoreConfig.Input("antiquant_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .DataTypeForBinQuery(
                {ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // antiquant_offset/quant_scale/quant_offset：W8 仅占位（checker 强制为空）；
        // W4 支持 antiquant_offset（fp16，与 scale 同形）；quant_offset 固定 UINT64。
        aicoreConfig.Input("antiquant_offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("quant_scale")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("quant_offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat(
                {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        // 注册到 MC62(DAV_3510 / ascend350)：与底座 WeightQuantBatchMatmulV2 一致，
        // 否则 aicoreConfig（含 A16W4 int4 组合）不会被注册，op-info 只剩 A16W8(int8/ND)，
        // 导致 A16W4 用例在引擎选择阶段报 DT_INT4 not supported。
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        this->AICore().AddConfig("ascend350", aicoreConfig);
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(FusedWeightQuantMatMul);
} // namespace ops
