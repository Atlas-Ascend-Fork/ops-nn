# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for Graph Mode (DynamicBlockMxQuant, V1 / V2)

try:
    from typing import Optional

    import torch
    from torchair.ge import attr
    from torchair.ge._ge_graph import (
        DataType,
        Tensor,
        TensorSpec,
        _ge_dtype_to_ge_proto_dtype,
        torch_dtype_value_to_ge_type,
        torch_dtype_value_to_ge_proto_type,
    )
    from torchair._ge_concrete_graph.compat_ir import ge_op, IrDef
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

# FLOAT4 输出每字节打包 2 个元素
FP4_PACK_FACTOR = 2
FP4_DST_TYPES = (296, 297)


def _pack_fp4_output_to_uint8(y, rank):
    """把逻辑形状的 FLOAT4 输出打包成 uint8（每字节 2 个元素）。"""
    from torchair._ge_concrete_graph import ge_apis as ge

    bit_shape = [1] * (rank - 1)
    bit_shape.append(FP4_PACK_FACTOR)
    div_x2 = ge.Cast(ge.Const(bit_shape), dst_type=DataType.DT_INT32)
    y_shape_fp4 = ge.Shape(y)
    y_shape_uint8 = ge.Div(y_shape_fp4, div_x2)
    y_shape_fp4_2bit = ge.ConcatV2(
        [
            y_shape_uint8,
            ge.Cast(ge.Const([FP4_PACK_FACTOR]), dst_type=DataType.DT_INT32),
        ],
        concat_dim=0,
        N=2,
    )
    y = ge.Bitcast(ge.Reshape(y, y_shape_fp4_2bit), type=DataType.DT_UINT8)
    y = ge.Reshape(y, y_shape_uint8)
    y.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_UINT8)
    return y


if _TORCHAIR_AVAILABLE:

    def _make_ir(with_max_low_bound: bool):
        ir = (
            IrDef("DynamicBlockMxQuant")
            .input("x", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .attr("round_mode", attr.Str("rint"))
            .attr("dst_type", attr.Int(40))
            .attr("scale_alg", attr.Int(0))
            .attr("dst_type_max", attr.Float(0.0))
        )
        if with_max_low_bound:
            ir = ir.attr("max_low_bound", attr.Float(0.0))
        return (
            ir.output(
                "y",
                "DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2",
            )
            .output("scale1", "DT_FLOAT8_E8M0")
            .output("scale2", "DT_FLOAT8_E8M0")
        )

    def DynamicBlockMxQuant(
        x: Tensor,
        *,
        round_mode: str = "rint",
        dst_type: int = 296,
        scale_alg: int = 0,
        dst_type_max: float = 0.0,
        max_low_bound: Optional[float] = None,
    ):
        """
        DynamicBlockMxQuant 的 GE op 封装。传入 max_low_bound 时透传该属性
        （对应 V2 接口），否则不设置该属性（对应 V1 接口）。

        REG_OP(DynamicBlockMxQuant)
            .INPUT(x, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
            .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
            .OUTPUT(scale1, TensorType({DT_FLOAT8_E8M0}))
            .OUTPUT(scale2, TensorType({DT_FLOAT8_E8M0}))
            .ATTR(round_mode, String, "rint")
            .ATTR(dst_type, Int, DT_FLOAT4_E2M1)
            .ATTR(scale_alg, Int, 0)
            .ATTR(dst_type_max, Float, 0.0)
            .ATTR(max_low_bound, Float, 0.0)
            .OP_END_FACTORY_REG(DynamicBlockMxQuant)
        """
        ge_dst_type = torch_dtype_value_to_ge_type(dst_type)
        attrs = {
            "round_mode": attr.Str(round_mode),
            "dst_type": attr.Int(ge_dst_type),
            "scale_alg": attr.Int(scale_alg),
            "dst_type_max": attr.Float(dst_type_max),
        }
        if max_low_bound is not None:
            attrs["max_low_bound"] = attr.Float(max_low_bound)
        return ge_op(
            op_type="DynamicBlockMxQuant",
            inputs={"x": x},
            attrs=attrs,
            outputs=["y", "scale1", "scale2"],
            ir=_make_ir(max_low_bound is not None),
        )

    def _convert_dynamic_block_mx_quant(
        x: Tensor,
        *,
        round_mode: str = "rint",
        dst_type: int = 296,
        scale_alg: int = 0,
        dst_type_max: float = 0.0,
        max_low_bound: Optional[float] = None,
        meta_outputs: TensorSpec = None,
    ):
        y, scale1, scale2 = DynamicBlockMxQuant(
            x,
            round_mode=round_mode,
            dst_type=dst_type,
            scale_alg=scale_alg,
            dst_type_max=dst_type_max,
            max_low_bound=max_low_bound,
        )
        y.desc.dtype = torch_dtype_value_to_ge_proto_type(dst_type)
        scale1.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_FLOAT8_E8M0)
        scale2.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_FLOAT8_E8M0)
        if dst_type in FP4_DST_TYPES:
            y = _pack_fp4_output_to_uint8(y, x.rank)
        return y, scale1, scale2

    # quant_mode -> graph backend.
    _QUANT_MODE_CONVERTERS = {
        0: _convert_dynamic_block_mx_quant,
    }

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.dynamic_block_quant.default)
    def convert_dynamic_block_quant(
        x: Tensor,
        quant_mode: int = 0,
        *,
        round_mode: str = "rint",
        dst_type: int = 296,
        scale_alg: int = 0,
        dst_type_max: float = 0.0,
        max_low_bound: Optional[float] = None,
        meta_outputs: TensorSpec = None,
    ):
        """dynamic_block_quant 图模式 Converter，按 quant_mode 分发。"""
        converter = _QUANT_MODE_CONVERTERS.get(quant_mode)
        if converter is None:
            raise ValueError(f"unsupported quant_mode in graph mode: {quant_mode}")
        return converter(
            x,
            round_mode=round_mode,
            dst_type=dst_type,
            scale_alg=scale_alg,
            dst_type_max=dst_type_max,
            max_low_bound=max_low_bound,
            meta_outputs=meta_outputs,
        )

else:

    def convert_dynamic_block_quant(*args, **kwargs):
        raise RuntimeError(
            "DynamicBlockMxQuant graph converter: torchair is not available."
        )
