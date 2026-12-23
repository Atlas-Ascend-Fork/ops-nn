# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for Graph Mode

try:
    from typing import Optional

    import torch
    from torchair._ge_concrete_graph import ge_apis as ge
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

    # Older TorchAir releases do not expose the HiFloat4 enum. Keep the
    # converter importable for those releases and only advertise HIF4 when the
    # graph runtime can represent it.
    _HIFLOAT4_GE_DTYPE = getattr(DataType, "DT_HIFLOAT4", None)
    _HIFLOAT4_SCALE_GE_DTYPE = getattr(DataType, "DT_HIFLOAT4_SCALE", None)

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _HIFLOAT4_GE_DTYPE = None
    _HIFLOAT4_SCALE_GE_DTYPE = None
    _TORCHAIR_AVAILABLE = False

BLOCK_FP8_QUANT_MODE = 0
MX_QUANT_MODE = 1
STATIC_HIFP8_QUANT_MODE = 2
DYNAMIC_HIFP8_QUANT_MODE = 3
HIF4_QUANT_MODE = 4
MX_QUANT_V2_MODE = 5
FLOAT8_E5M2 = 291
GE_DTYPE_FLOAT8_E4M3FN = 36


def _resolve_dst_type(dst_type, quant_mode):
    if quant_mode not in (
        BLOCK_FP8_QUANT_MODE,
        MX_QUANT_MODE,
        STATIC_HIFP8_QUANT_MODE,
        DYNAMIC_HIFP8_QUANT_MODE,
        HIF4_QUANT_MODE,
        MX_QUANT_V2_MODE,
    ):
        raise RuntimeError(
            f"quant_mode should be 0, 1, 2, 3, 4 or 5, but got {quant_mode}"
        )
    if quant_mode in (STATIC_HIFP8_QUANT_MODE, DYNAMIC_HIFP8_QUANT_MODE):
        return DataType.DT_HIFLOAT8
    if quant_mode == HIF4_QUANT_MODE:
        if _HIFLOAT4_GE_DTYPE is None:
            raise RuntimeError("current torchair does not support HIFP4")
        return _HIFLOAT4_GE_DTYPE

    try:
        resolved = torch_dtype_value_to_ge_type(dst_type)
    except RuntimeError as exc:
        raise RuntimeError(f"unsupported dst_type: {dst_type}") from exc

    supported = (
        DataType.DT_FLOAT8_E5M2,
        DataType.DT_FLOAT8_E4M3FN,
        DataType.DT_FLOAT4_E2M1,
        DataType.DT_FLOAT4_E1M2,
    )
    if resolved not in supported:
        raise RuntimeError(f"unsupported dst_type: {dst_type}")
    if quant_mode != MX_QUANT_MODE and resolved in (
        DataType.DT_FLOAT4_E2M1,
        DataType.DT_FLOAT4_E1M2,
    ):
        raise RuntimeError("dst_type FLOAT4_E2M1/FLOAT4_E1M2 requires quant_mode=1")
    return resolved


def _resolve_output_proto_dtype(dst_type, y_dtype):
    if y_dtype == DataType.DT_HIFLOAT8 or (
        _HIFLOAT4_GE_DTYPE is not None and y_dtype == _HIFLOAT4_GE_DTYPE
    ):
        return _ge_dtype_to_ge_proto_dtype(y_dtype)
    return torch_dtype_value_to_ge_proto_type(dst_type)


def _is_fp4_dtype(y_dtype):
    return y_dtype in (
        DataType.DT_FLOAT4_E2M1,
        DataType.DT_FLOAT4_E1M2,
    ) or (_HIFLOAT4_GE_DTYPE is not None and y_dtype == _HIFLOAT4_GE_DTYPE)


def _pack_fp4_output_to_uint8(y, rank):
    bit_shape = [1] * (rank - 1)
    bit_shape.append(2)
    div_x2 = ge.Cast(ge.Const(bit_shape), dst_type=DataType.DT_INT32)
    y_shape_fp4 = ge.Shape(y)
    y_shape_uint8 = ge.Div(y_shape_fp4, div_x2)
    y_shape_fp4_2bit = ge.ConcatV2(
        [y_shape_uint8, ge.Cast(ge.Const([2]), dst_type=DataType.DT_INT32)],
        concat_dim=0,
        N=2,
    )
    y = ge.Bitcast(ge.Reshape(y, y_shape_fp4_2bit), type=DataType.DT_UINT8)
    y = ge.Reshape(y, y_shape_uint8)
    y.desc.dtype = _ge_dtype_to_ge_proto_dtype(DataType.DT_UINT8)
    return y


if _TORCHAIR_AVAILABLE:
    _HIFLOAT4_IR = ", DT_HIFLOAT4" if _HIFLOAT4_GE_DTYPE is not None else ""
    _HIFLOAT4_SCALE_IR = (
        ", DT_HIFLOAT4_SCALE" if _HIFLOAT4_SCALE_GE_DTYPE is not None else ""
    )

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.swiglu_group_quant.default)
    def convert_swiglu_group_quant(
        x: Tensor,
        weight: Optional[Tensor] = None,
        group_index: Optional[Tensor] = None,
        scale: Optional[Tensor] = None,
        *,
        dst_type: int = FLOAT8_E5M2,
        quant_mode: int = BLOCK_FP8_QUANT_MODE,
        block_size: int = 0,
        round_scale: bool = False,
        clamp_limit: float = -1.0,
        dst_type_max: float = 15.0,
        output_origin: bool = False,
        alpha: float = 1.0,
        bias: float = 0.0,
        group_list_type: int = 1,
        scale_alg: int = 0,
        meta_outputs: TensorSpec = None,
    ):
        if scale_alg not in (0, 1):
            raise RuntimeError(
                f"scale_alg must be 0 (mse_first) or 1 (unbiased), got {scale_alg}"
            )
        if scale_alg == 1 and quant_mode != HIF4_QUANT_MODE:
            raise RuntimeError(
                "scale_alg=1 (unbiased) is only supported when quant_mode=4 (HiFloat4)"
            )
        if quant_mode in (
            STATIC_HIFP8_QUANT_MODE,
            DYNAMIC_HIFP8_QUANT_MODE,
            HIF4_QUANT_MODE,
        ) and (alpha != 1.0 or bias != 0.0):
            raise RuntimeError(
                "alpha/bias only support quant_mode=5, got " + str(quant_mode)
            )
        y_dtype = _resolve_dst_type(dst_type, quant_mode)

        inputs = {"x": x}
        if weight is not None:
            inputs["weight"] = weight
        if group_index is not None:
            inputs["group_index"] = group_index
        if scale is not None:
            inputs["scale"] = scale

        y, y_scale, y_origin = ge_op(
            op_type="SwigluGroupQuant",
            inputs=inputs,
            attrs={
                "dst_type": attr.Int(y_dtype),
                "quant_mode": attr.Int(quant_mode),
                "block_size": attr.Int(block_size),
                "round_scale": attr.Bool(round_scale),
                "clamp_limit": attr.Float(clamp_limit),
                "dst_type_max": attr.Float(dst_type_max),
                "output_origin": attr.Bool(output_origin),
                "alpha": attr.Float(alpha),
                "bias": attr.Float(bias),
                "group_list_type": attr.Int(group_list_type),
                "scale_alg": attr.Int(scale_alg),
            },
            outputs=["y", "y_scale", "y_origin"],
            ir=IrDef("SwigluGroupQuant")
            .input("x", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .optional_input("weight", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .optional_input("group_index", "DT_INT64")
            .optional_input("scale", "DT_FLOAT")
            .attr("dst_type", attr.Int(GE_DTYPE_FLOAT8_E4M3FN))
            .attr("quant_mode", attr.Int(0))
            .attr("block_size", attr.Int(0))
            .attr("round_scale", attr.Bool(False))
            .attr("clamp_limit", attr.Float(-1.0))
            .attr("dst_type_max", attr.Float(15.0))
            .attr("output_origin", attr.Bool(False))
            .attr("alpha", attr.Float(1.0))
            .attr("bias", attr.Float(0.0))
            .attr("group_list_type", attr.Int(1))
            .attr("scale_alg", attr.Int(0))
            .output(
                "y",
                "DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2, DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_HIFLOAT8"
                + _HIFLOAT4_IR,
            )
            .output("y_scale", "DT_FLOAT, DT_FLOAT8_E8M0" + _HIFLOAT4_SCALE_IR)
            .output("y_origin", "DT_FLOAT16, DT_BF16, DT_FLOAT"),
        )

        y.desc.dtype = _resolve_output_proto_dtype(dst_type, y_dtype)
        if quant_mode in (MX_QUANT_MODE, MX_QUANT_V2_MODE):
            y_scale_dtype = DataType.DT_FLOAT8_E8M0
        elif quant_mode == HIF4_QUANT_MODE:
            # _resolve_dst_type above has already checked the HIF4 data type.
            if _HIFLOAT4_SCALE_GE_DTYPE is None:
                raise RuntimeError("current torchair does not support HIFP4 scale")
            y_scale_dtype = _HIFLOAT4_SCALE_GE_DTYPE
        else:
            y_scale_dtype = DataType.DT_FLOAT
        y_scale.desc.dtype = _ge_dtype_to_ge_proto_dtype(y_scale_dtype)
        if output_origin:
            y_origin.desc.dtype = x.desc.dtype
        else:
            y_origin = ge.Fill([0], ge.Cast(0.0, dst_type=x.dtype))
        if _is_fp4_dtype(y_dtype):
            y = _pack_fp4_output_to_uint8(y, x.rank)
        return y, y_scale, y_origin

else:

    def convert_swiglu_group_quant(*args, **kwargs):
        raise RuntimeError(
            "SwigluGroupQuant graph converter: torchair is not available."
        )
