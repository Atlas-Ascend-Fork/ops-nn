# coding=utf-8
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


try:
    import torch
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge import attr, DataType
    from torchair.ge._ge_graph import Tensor, TensorSpec, _ge_dtype_to_ge_proto_dtype
    from torchair._ge_concrete_graph.compat_ir import ge_op, IrDef
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )

    # Older TorchAir releases do not expose the HiFloat4 enum. Keep the
    # converter importable for those releases and only advertise HIF4 when the
    # graph runtime can represent it.
    _HIFLOAT4_GE_DTYPE = getattr(DataType, "DT_HIFLOAT4", None)
    _HIFLOAT4_SCALE_GE_DTYPE = getattr(DataType, "DT_HIFLOAT4_SCALE", None)

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

# 整行chunk上限（EPR），与 csrc/meta 的防呆约束一致
MAX_EPR = 3072
QUANT_MODE_HI_F4 = 1

if _TORCHAIR_AVAILABLE:
    # standalone torchair exposes attr.String while the torch_npu-bundled
    # variant names it attr.Str — support both.
    _StrAttr = getattr(attr, "String", None) or attr.Str
    # quant_mode = 1 (hifloat4 quantization) adds the HIFLOAT4 output pair to the IR
    _HIFLOAT4_IR = ", DT_HIFLOAT4" if _HIFLOAT4_GE_DTYPE is not None else ""
    _HIFLOAT4_SCALE_IR = (
        ", DT_HIFLOAT4_SCALE" if _HIFLOAT4_SCALE_GE_DTYPE is not None else ""
    )

    def _pack_hif4_to_uint8(y, rank):
        bit_shape = [1] * (rank - 1)
        bit_shape.append(2)
        div_x2 = ge.Cast(ge.Const(bit_shape), dst_type=DataType.DT_INT32)
        y_shape_hif4 = ge.Shape(y)
        y_shape_uint8 = ge.Div(y_shape_hif4, div_x2)
        y_shape_hif4_2bit = ge.ConcatV2(
            [y_shape_uint8, ge.Cast(ge.Const([2]), dst_type=DataType.DT_INT32)],
            concat_dim=0,
            N=2,
        )
        y = ge.Bitcast(ge.Reshape(y, y_shape_hif4_2bit), type=DataType.DT_UINT8)
        y = ge.Reshape(y, y_shape_uint8)
        y.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_UINT8)
        return y

    def SituGluGroupQuant(
        x: Tensor,
        weight: Tensor = None,
        group_index: Tensor = None,
        *,
        beta: float = 1.0,
        linear_beta: float = 0.0,
        activate_left: bool = False,
        axis: int = -1,
        quant_mode: int = 0,
        dst_type: int = 36,
        dst_type_max: float = 0.0,
        round_mode: str = "rint",
        group_list_type: int = 0,
    ):
        """
        SituGluGroupQuant 的 GE op 封装，REG_OP 的 IR 定义如下（独立移植自
        cann-recipes-infer SituGluGroupQuant；非合并版）：

        REG_OP(SituGluGroupQuant)
            .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
            .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
            .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
            .OUTPUT(y, TensorType({DT_FLOAT8_E4M3FN, DT_HIFLOAT4}))
            .OUTPUT(y_scale, TensorType({DT_FLOAT8_E8M0, DT_HIFLOAT4_SCALE}))
            .ATTR(beta, Float, 1.0f)
            .ATTR(linear_beta, Float, 0.0f)
            .ATTR(activate_left, Bool, false)
            .ATTR(axis, Int, -1)
            .ATTR(quant_mode, Int, 0)
            .ATTR(dst_type, Int, 36)
            .ATTR(dst_type_max, Float, 0.0f)
            .ATTR(round_mode, String, "rint")
            .ATTR(group_list_type, Int, 0)
            .OP_END_FACTORY_REG(SituGluGroupQuant)
        """
        inputs = {"x": x}
        if weight is not None:
            inputs["weight"] = weight
        if group_index is not None:
            inputs["group_index"] = group_index
        return ge_op(
            op_type="SituGluGroupQuant",
            inputs=inputs,
            attrs={
                "beta": attr.Float(beta),
                "linear_beta": attr.Float(linear_beta),
                "activate_left": attr.Bool(activate_left),
                "axis": attr.Int(axis),
                "quant_mode": attr.Int(quant_mode),
                "dst_type": attr.Int(dst_type),
                "dst_type_max": attr.Float(dst_type_max),
                "round_mode": _StrAttr(round_mode),
                "group_list_type": attr.Int(group_list_type),
            },
            outputs=["y", "y_scale"],
            ir=IrDef("SituGluGroupQuant")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("weight", "DT_FLOAT")
            .input("group_index", "DT_INT64")
            .attr("beta", attr.Float(1.0))
            .attr("linear_beta", attr.Float(0.0))
            .attr("activate_left", attr.Bool(False))
            .attr("axis", attr.Int(-1))
            .attr("quant_mode", attr.Int(0))
            .attr("dst_type", attr.Int(36))
            .attr("dst_type_max", attr.Float(0.0))
            .attr("round_mode", _StrAttr("rint"))
            .attr("group_list_type", attr.Int(0))
            .output("y", "DT_FLOAT8_E4M3FN" + _HIFLOAT4_IR)
            .output("y_scale", "DT_FLOAT8_E8M0" + _HIFLOAT4_SCALE_IR),
        )

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.situ_glu_group_quant.default)
    def convert_situ_glu_group_quant(
        x: Tensor,
        weight: Tensor = None,
        group_index: Tensor = None,
        *,
        beta: float = 1.0,
        linear_beta: float = 0.0,
        activate_left: bool = False,
        axis: int = -1,
        quant_mode: int = 0,
        dst_type: int = 36,
        dst_type_max: float = 0.0,
        round_mode: str = "rint",
        group_list_type: int = 0,
        meta_outputs: TensorSpec = None,
    ):
        """situ_glu_group_quant 图模式 Converter，参数顺序与 schema 一致。"""
        y, y_scale = SituGluGroupQuant(
            x,
            weight,
            group_index,
            beta=beta,
            linear_beta=linear_beta,
            activate_left=activate_left,
            axis=axis,
            quant_mode=quant_mode,
            dst_type=dst_type,
            dst_type_max=dst_type_max,
            round_mode=round_mode,
            group_list_type=group_list_type,
        )
        if quant_mode == QUANT_MODE_HI_F4:
            # torch contract of the meta kernel: y is the packed uint8 carrier (two HIFLOAT4 values per
            # byte) and y_scale the float32 carrier of the 32-bit scale payload
            if _HIFLOAT4_GE_DTYPE is None or _HIFLOAT4_SCALE_GE_DTYPE is None:
                raise RuntimeError("current torchair does not support HIFP4")
            y.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_HIFLOAT4)
            y = _pack_hif4_to_uint8(y, x.rank)
            y_scale.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_HIFLOAT4_SCALE)
            y_scale = ge.Bitcast(y_scale, type=DataType.DT_FLOAT)
        return y, y_scale

else:

    def convert_situ_glu_group_quant(*args, **kwargs):
        raise RuntimeError(
            "SituGluGroupQuant graph converter: torchair is not available."
        )
