#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import logging

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


def _numpy_hifloat8():
    try:
        from ttk.utilities import numpy_hifloat8

        return numpy_hifloat8()
    except ImportError:
        from ttk.utilities.dtypes import resolve_numpy_dtype

        return resolve_numpy_dtype("hifloat8")


__golden__ = {
    "aclnn": {
        "aclnnConvolution": "aclnn_convolution_golden",
        "aclnnConvTbc": "aclnn_conv_tbc_golden",
        "aclnnConvDepthwise2d": "aclnn_conv_depthwise2d_golden",
        "aclnnQuantConvolution": "aclnn_quant_conv_golden",
    },
    "e2e": {
        "torch.conv1d": "torch_conv1d_golden",
        "torch.conv2d": "torch_conv2d_golden",
        "torch.conv3d": "torch_conv3d_golden",
        "torch.nn.functional.conv1d": "torch_conv1d_golden",
        "torch.nn.functional.conv2d": "torch_conv2d_golden",
        "torch.nn.functional.conv3d": "torch_conv3d_golden",
        "torch.ops.aten.convolution": "aten_convolution_golden",
        "torch_npu.npu_conv2d": "torch_conv2d_golden",
        "torch_npu.npu_conv3d": "torch_conv3d_golden",
        "torch_npu.npu_quant_conv2d": "torch_npu_quant_conv2d_golden",
    },
}


def get_conv_dim(input_shape, weight_shape):
    """
    Determine convolution dimension from tensor shapes.
    Returns: 1, 2, or 3
    """
    input_spatial_dims = len(input_shape) - 2
    weight_spatial_dims = len(weight_shape) - 2
    return max(input_spatial_dims, weight_spatial_dims)


def to_float32(t):
    """Convert torch tensor or numpy array to float32."""
    if t is None:
        return None
    if isinstance(t, (int, float)):
        return np.float32(t)
    if isinstance(t, torch.Tensor):
        dtype_str = str(t.dtype)
        if any(
            s in dtype_str for s in ["hifloat8", "float8", "float4", "int4", "bfloat16"]
        ):
            return t.float()
        return t.to(torch.float32)
    return t.astype(np.float32)


def ensure_list(param, num_dims):
    """Ensure parameter is a list with correct number of dimensions."""
    if isinstance(param, (list, tuple)):
        if len(param) == num_dims:
            return list(param)
        elif len(param) == 1:
            return [int(param[0])] * num_dims
        return list(param)
    return [int(param)] * num_dims


def _conv_output_shape(
    input_shape,
    weight_shape,
    stride,
    padding,
    dilation,
    transposed,
    outputPadding,
    groups=1,
):
    """Compute the output shape (N, Cout, spatial...) of a convolution from input and weight shapes."""
    conv_dim = len(input_shape) - 2
    stride = ensure_list(stride, conv_dim)
    dilation = ensure_list(dilation, conv_dim)
    outputPadding = ensure_list(outputPadding, conv_dim)
    if isinstance(padding, (list, tuple)):
        padding = [int(p) for p in padding]
    else:
        padding = [int(padding)] * conv_dim
    if len(padding) == 1:
        padding = padding * conv_dim
    if len(padding) == conv_dim:
        pad_begin = pad_end = padding
    else:
        pad_begin, pad_end = padding[0::2], padding[1::2]
    out_channels = weight_shape[1] * groups if transposed else weight_shape[0]
    shape = [input_shape[0], out_channels]
    for i in range(conv_dim):
        kernel = weight_shape[2 + i]
        if transposed:
            size = (
                (input_shape[2 + i] - 1) * stride[i]
                - pad_begin[i]
                - pad_end[i]
                + dilation[i] * (kernel - 1)
                + outputPadding[i]
                + 1
            )
        else:
            size = (
                input_shape[2 + i]
                + pad_begin[i]
                + pad_end[i]
                - dilation[i] * (kernel - 1)
                - 1
            ) // stride[i] + 1
        shape.append(size)
    return tuple(shape)


def simulate_hf32_precision(data):
    """Simulate HF32: round fp32 mantissa to 10 bits (19 bits total), RNE (round-to-nearest-even)."""
    bits = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
    shift = 13
    mask = np.uint32((1 << shift) - 1)
    half = np.uint32(1 << (shift - 1))
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * np.uint32(1 << shift)
    return rounded.view(np.float32)


def normalize_promoted_dtype(dtype_str):
    """TTK Promote会把float32无损升为float64, 导致golden误判非fp32场景而跳过HF32模拟.
    该还原不影响数值(float32→float64无损), 仅恢复按声明dtype选择硬件数值语义的判定."""
    return "float32" if dtype_str == "float64" else dtype_str


def convert_output_dtype(out, output_dtype):
    """
    Convert output array to target dtype.

    Args:
        out: Output numpy array
        output_dtype: Target dtype - can be str, torch.dtype, int (torch_npu dtype code)

    Returns:
        numpy array with target dtype
    """
    dtype_map = {
        "float16": (np.float16, False),
        "float32": (np.float32, False),
        "bfloat16": ("ml_dtypes.bfloat16", False),
        "hifloat8": ("en_dtypes.hifloat8", True),
        "float8_e4m3fn": ("ml_dtypes.float8_e4m3fn", True),
        "int8": (np.int8, False),
        "int32": (np.int32, False),
    }
    dtype_torch_npu_map = {
        256: "float32",
        257: "float16",
        258: "int8",
        283: "bfloat16",
        290: "hifloat8",
        292: "float8_e4m3fn",
    }

    if isinstance(output_dtype, int):
        dtype_name = dtype_torch_npu_map.get(output_dtype, "float32")
    elif isinstance(output_dtype, torch.dtype):
        dtype_name = str(output_dtype).split(".")[-1]
    else:
        dtype_name = output_dtype

    dtype_info = dtype_map.get(dtype_name)
    if dtype_info is None:
        return out.astype(np.float32)

    dtype_ref, is_npu_dtype = dtype_info
    # fp16 按 IEEE 语义直接窄化，溢出为 ±inf，不做额外裁剪。

    if isinstance(dtype_ref, str):
        module_name, dtype_cls_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(
                __import__(module_name, fromlist=[dtype_cls_name]), dtype_cls_name
            )
        except (ImportError, AttributeError):
            raise RuntimeError(
                f"{module_name} is required for {output_dtype}. "
                f"Install: pip install {module_name}"
            )
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    if is_npu_dtype:
        out = out.view(np.uint8)

    return out


def decode_scale_tensor(scale_tensor):
    """Decode int64/uint64 scale tensor to float32.

    NPU fixpipe hardware (set_quant_pre) extracts bits[31:13] (19 bits:
    1 sign + 8 exp + 10 mantissa) from the uint64 and interprets them as
    fp32 for dequant multiply.
    Golden must replicate: mask low 13 bits to zero, then view as fp32.
    """
    if scale_tensor is None:
        return None
    if isinstance(scale_tensor, (int, float)):
        return np.array([float(scale_tensor)], dtype=np.float32)

    def _decode_u64(arr):
        u32 = arr.astype(np.uint32)
        # NPU取bits[31:13]共19位作为fp32 → 掩码低13位
        u32 = np.bitwise_and(u32, np.uint32(0xFFFFE000))
        return u32.view(np.float32)

    if isinstance(scale_tensor, np.ndarray):
        if scale_tensor.dtype == np.int64 or scale_tensor.dtype == np.uint64:
            return _decode_u64(scale_tensor)
        return scale_tensor.astype(np.float32)

    if isinstance(scale_tensor, torch.Tensor):
        np_arr = scale_tensor.cpu().numpy()
        if np_arr.dtype == np.int64 or np_arr.dtype == np.uint64:
            return _decode_u64(np_arr)
        return np_arr.astype(np.float32)

    return np.array(scale_tensor, dtype=np.float32)


def _compute_conv_forward(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    groups,
    conv_dim,
    transposed=False,
    outputPadding=0,
    cubeMathType=0,
    output_shape=None,
    must_keep_origin_dtype=False,
):
    stride = ensure_list(stride, conv_dim)
    dilation = ensure_list(dilation, conv_dim)
    outputPadding = ensure_list(outputPadding, conv_dim)

    input_dtype_str = (
        str(input.dtype).split(".")[-1]
        if isinstance(input, torch.Tensor)
        else (str(input.dtype) if hasattr(input, "dtype") else "")
    )
    raw_input_dtype_str = input_dtype_str
    input_dtype_str = normalize_promoted_dtype(input_dtype_str)
    weight_dtype_str = (
        str(weight.dtype).split(".")[-1]
        if isinstance(weight, torch.Tensor)
        else (str(weight.dtype) if hasattr(weight, "dtype") else "")
    )
    weight_dtype_str = normalize_promoted_dtype(weight_dtype_str)

    need_upcast = False
    if "hifloat8" in input_dtype_str or "hifloat8" in weight_dtype_str:
        need_upcast = True
    elif "float8" in input_dtype_str or "float8" in weight_dtype_str:
        need_upcast = True
    elif "bfloat16" in input_dtype_str:
        need_upcast = True
    else:
        need_upcast = True

    if need_upcast:
        input = to_float32(input)
        weight = to_float32(weight)
        if bias is not None and not isinstance(bias, (int, float)):
            bias = to_float32(bias)

    if isinstance(input, np.ndarray):
        input = torch.from_numpy(input)
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight)
    if bias is not None and isinstance(bias, np.ndarray):
        bias = torch.from_numpy(bias)

    is_bias_split = False
    if transposed and bias is not None and conv_dim == 3:
        is_bias_split = True

    is_torch_pad = True
    transposed_crop = None
    if isinstance(padding, (list, tuple)) and len(padding) > conv_dim:
        if not transposed:
            is_torch_pad = False
            if conv_dim == 1 and len(padding) == 2:
                input = F.pad(input, (padding[0], padding[1]))
                padding = [0]
            elif conv_dim == 2 and len(padding) == 4:
                input = F.pad(input, (padding[2], padding[3], padding[0], padding[1]))
                padding = [0, 0]
            elif conv_dim == 3 and len(padding) == 6:
                input = F.pad(
                    input,
                    (
                        padding[4],
                        padding[5],
                        padding[2],
                        padding[3],
                        padding[0],
                        padding[1],
                    ),
                )
                padding = [0, 0, 0]
            else:
                padding = ensure_list(padding, conv_dim)
        else:
            if conv_dim == 1 and len(padding) == 2:
                transposed_crop = (padding[0], padding[1])
                padding = [0]
            elif conv_dim == 2 and len(padding) == 4:
                transposed_crop = (padding[0], padding[1], padding[2], padding[3])
                padding = [0, 0]
            elif conv_dim == 3 and len(padding) == 6:
                transposed_crop = (
                    padding[0],
                    padding[1],
                    padding[2],
                    padding[3],
                    padding[4],
                    padding[5],
                )
                padding = [0, 0, 0]
            else:
                padding = ensure_list(padding, conv_dim)
    else:
        padding = ensure_list(padding, conv_dim)

    res_quant_dtype = None
    # promote dtype(GetUpperFloatDataType): input/weight 一致取该 dtype, 不一致(或含 fp32)为 FP32。
    # 提到分支外，供 not transposed / transposed 两条路径共用同一门控。
    promote = input_dtype_str if input_dtype_str == weight_dtype_str else "float32"
    if conv_dim in (1, 2, 3) and not transposed:
        # 1) promote dtype(GetUpperFloatDataType): input/weight一致取该dtype, 不一致(或含fp32)为FP32;
        # 2) cubeMathType==2(USE_FP16, CalcUseFp16PromoteType): 输入/权重/bias统一量化到FP16网格,
        #    结果量化FP16(UpdateOutputDtype强制outputDtype=FP16)后cast到用户输出dtype;
        # 3) cubeMathType in {1,3}(NeedCubeGoHF32): 输入/权重HF32化(bias不裁剪), 结果FP32;
        # 4) cubeMathType==0(KEEP_DTYPE): 保持promote dtype, 不做HF32模拟;
        # 5) bf16/fp16输入(UpdateOutputDtype): 结果先量化到promote dtype再cast到用户输出dtype
        if promote in ("float32", "bfloat16", "float16"):
            # e2e/torch eager 对非 fp32 输入按 must_keep_origin_dtype 注入、不触发降精度，
            # 此时 cubeMathType=2 的降精度不生效（与转置路径同一语义）。
            if cubeMathType == 2 and not must_keep_origin_dtype:
                input = input.to(torch.float16).to(torch.float32)
                weight = weight.to(torch.float16).to(torch.float32)
                if bias is not None and not isinstance(bias, (int, float)):
                    bias = bias.to(torch.float16).to(torch.float32)
                res_quant_dtype = torch.float16
            elif cubeMathType != 2:
                if promote == "float32" and cubeMathType in (1, 3):
                    input = torch.from_numpy(
                        simulate_hf32_precision(input.numpy().astype(np.float32))
                    )
                    weight = torch.from_numpy(
                        simulate_hf32_precision(weight.numpy().astype(np.float32))
                    )
                if promote in ("bfloat16", "float16"):
                    if bias is not None and not isinstance(bias, (int, float)):
                        bias_quant = (
                            torch.bfloat16 if promote == "bfloat16" else torch.float16
                        )
                        bias = bias.to(bias_quant).to(torch.float32)
                    res_quant_dtype = (
                        torch.bfloat16 if promote == "bfloat16" else torch.float16
                    )

    # cubeMathType==2 (USE_FP16) 对 transposed 分支同样生效：aclnn 直调路径下设备会把
    # input/weight 量化到 FP16 网格，并把结果先量化到 FP16 再 cast 到输出 dtype；
    # bias 在 Regbase(950) 转置路径由 UpdateInputDtype 强制转为 fp32，不做 FP16 网格量化。
    # e2e/torch eager 路径对非 fp32 输入按 must_keep_origin_dtype 注入、不触发降精度，
    # 设备保持原始精度（结果直接舍入到输出 dtype，不经过 FP16），故该路径跳过本块。
    # 与上面保持同一 dtype 门控：HIFLOAT8/FLOAT8 等 promote 不在白名单的输入保留原 fp32
    # 计算路径，避免把超出 fp16 量程（±65504）的值先压成 inf 造成新的比对偏差。
    if (
        conv_dim in (1, 2, 3)
        and transposed
        and cubeMathType == 2
        and promote in ("float32", "bfloat16", "float16")
        and not must_keep_origin_dtype
    ):
        input = input.to(torch.float16).to(torch.float32)
        weight = weight.to(torch.float16).to(torch.float32)
        # 设备对转置路径同样执行输出量化：结果先量化到 FP16，再转换到输出 dtype
        # （与非转置路径一致）。
        res_quant_dtype = torch.float16

    # 新增：CMT∈{1,3}(NeedCubeGoHF32) 对 transposed 分支同样生效。基准实现只在
    # 非转置路径做 HF32 模拟，转置用例在设备 HF32 通路下与精确 fp32 口径不一致。
    # 与 NeedCubeGoHF32 语义保持一致：输入/权重 HF32 化，bias 不裁剪，结果 FP32。
    if (
        conv_dim in (1, 2, 3)
        and transposed
        and cubeMathType in (1, 3)
        and promote == "float32"
    ):
        input = torch.from_numpy(
            simulate_hf32_precision(input.numpy().astype(np.float32))
        )
        weight = torch.from_numpy(
            simulate_hf32_precision(weight.numpy().astype(np.float32))
        )

    use_fp64_reference = (
        raw_input_dtype_str == "float64" and promote == "float32" and cubeMathType == 0
    )
    if use_fp64_reference:
        input = input.to(torch.float64)
        weight = weight.to(torch.float64)
        if bias is not None and not isinstance(bias, (int, float)):
            bias = bias.to(torch.float64)

    if transposed:
        conv_bias = None if is_bias_split else bias
        if conv_dim == 1:
            out = F.conv_transpose1d(
                input,
                weight,
                bias=conv_bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                output_padding=outputPadding,
            )
        elif conv_dim == 2:
            out = F.conv_transpose2d(
                input,
                weight,
                bias=conv_bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                output_padding=outputPadding,
            )
            if output_shape is not None and (not is_torch_pad):
                Hi, Wi = output_shape[2], output_shape[3]
                out = out[:, :, :Hi, :Wi]
        elif conv_dim == 3:
            out = F.conv_transpose3d(
                input,
                weight,
                bias=None,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                output_padding=outputPadding,
            )
        else:
            out = torch.ops.aten.convolution(
                input,
                weight,
                conv_bias,
                stride,
                padding,
                dilation,
                transposed,
                outputPadding,
                groups,
            )
    else:
        out = torch.ops.aten.convolution(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            outputPadding,
            groups,
        )

    if transposed and transposed_crop is not None:
        if conv_dim == 1:
            c_left, c_right = transposed_crop
            out = out[:, :, c_left : out.shape[2] - c_right]
        elif conv_dim == 2:
            c_top, c_bottom, c_left, c_right = transposed_crop
            out = out[
                :, :, c_top : out.shape[2] - c_bottom, c_left : out.shape[3] - c_right
            ]
        elif conv_dim == 3:
            c_front, c_back, c_top, c_bottom, c_left, c_right = transposed_crop
            out = out[
                :,
                :,
                c_front : out.shape[2] - c_back,
                c_top : out.shape[3] - c_bottom,
                c_left : out.shape[4] - c_right,
            ]

    if is_bias_split and bias is not None:
        if conv_dim == 1:
            bias_expanded = bias.unsqueeze(0).unsqueeze(2)
        elif conv_dim == 2:
            bias_expanded = bias.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        elif conv_dim == 3:
            bias_expanded = bias.unsqueeze(0).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        else:
            bias_expanded = bias
        out = out + bias_expanded.to(out.dtype)

    if res_quant_dtype is not None and isinstance(out, torch.Tensor):
        # 设备侧分两步：底层二进制以 upperDtype 输出 Conv 结果，再 cast 到用户输出 dtype。
        # 此处只执行第一步（量化到中间 dtype，避免与设备之间的双重舍入差异），
        # 第二步由各入口按各自的输出 dtype 信息完成：
        #   - e2e 入口 aten_convolution_golden 按 input.dtype cast 回；
        #   - aclnn 入口 aclnn_convolution_golden 按用例声明的 tensor_dtypes cast 回。
        out = out.to(res_quant_dtype)

    if "hifloat8" in input_dtype_str or "hifloat8" in weight_dtype_str:
        out = torch.from_numpy(out.numpy().astype(_numpy_hifloat8()).astype(np.float32))

    return out


def aclnn_convolution_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    transposed: bool = False,
    outputPadding: Union[int, List[int]] = 0,
    groups: int = 1,
    output=None,
    cubeMathType: int = 0,
    **kwargs,
):
    """
    ACLNN API golden for aclnnConvolution.
    Parameter names and order follow aclnn_convolution.h:
    aclnnConvolutionGetWorkspaceSize(input, weight, bias, stride, padding, dilation,
                                      transposed, outputPadding, groups, output, cubeMathType)

    Supports 1D, 2D, 3D convolutions based on input tensor dimensions.
    Data types: FLOAT, FLOAT16, BFLOAT16, HIFLOAT8, FLOAT8_E4M3FN
    Formats: NCL, NCHW, NCDHW
    """
    input_shape = (
        input.shape
        if isinstance(input, torch.Tensor) or hasattr(input, "shape")
        else None
    )
    weight_shape = (
        weight.shape
        if isinstance(weight, torch.Tensor) or hasattr(weight, "shape")
        else None
    )
    conv_dim = get_conv_dim(input_shape, weight_shape)

    output_tensor_indexes = kwargs.get("output_tensor_indexes", [3])
    output_tensor_index = (
        output_tensor_indexes[0]
        if isinstance(output_tensor_indexes, (list, tuple))
        else output_tensor_indexes
    )
    tensor_view_shapes = kwargs.get("tensor_view_shapes", None)
    output_shape = None
    if tensor_view_shapes is not None and output_tensor_index < len(tensor_view_shapes):
        output_shape = tensor_view_shapes[output_tensor_index]

    check_shape = output_shape
    if check_shape is None and input_shape is not None and weight_shape is not None:
        check_shape = _conv_output_shape(
            input_shape,
            weight_shape,
            stride,
            padding,
            dilation,
            transposed,
            outputPadding,
            groups,
        )

    if any(d == 0 for d in check_shape):
        out = torch.empty(tuple(int(d) for d in check_shape), dtype=torch.float32)
    else:
        out = _compute_conv_forward(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            conv_dim,
            transposed,
            outputPadding,
            cubeMathType,
            output_shape,
        )

    output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
    output_dtype = kwargs.get("tensor_dtypes")[output_tensor_index]

    if output_dtype == "hifloat8":
        out_np = out.float().numpy() if isinstance(out, torch.Tensor) else out
        out = out_np.astype(_numpy_hifloat8(), copy=False)
    elif output_dtype == "float8_e4m3fn":
        out = out.to(torch.float8_e4m3fn)
    else:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "float64": torch.float64,
        }
        target_dtype = dtype_map.get(output_dtype, torch.float32)
        if not (isinstance(out, torch.Tensor) and out.dtype == torch.float64):
            out = out.to(target_dtype)

    return out


def aclnn_conv_tbc_golden(
    self, weight, bias=None, pad: int = 0, output=None, cubeMathType: int = 0, **kwargs
):
    """
    ACLNN API golden for aclnnConvTbc.
    Parameter names and order follow aclnn_convolution.h:
    aclnnConvTbcGetWorkspaceSize(self, weight, bias, pad, output, cubeMathType)

    TBC format: (T, B, C) where T is time/sequence, B is batch, C is channels.
    Equivalent to conv1d with input shape (B, C, T).
    Data types: FLOAT, FLOAT16, BFLOAT16, HIFLOAT8
    Formats: ND, NCL
    """
    if isinstance(self, np.ndarray):
        self = torch.from_numpy(self.astype(np.float32))
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight.astype(np.float32))
    if bias is not None and isinstance(bias, np.ndarray):
        bias = torch.from_numpy(bias.astype(np.float32))

    # 记录原始声明 dtype（to_float32 归一前）：cubeMathType=2(USE_FP16) 的实现
    # 路径按原始 dtype 决策（CalcUseFp16PromoteType：fp16/fp32/bf16 一律 DT_FLOAT16）
    if isinstance(self, torch.Tensor):
        origin_dtype_str = normalize_promoted_dtype(str(self.dtype).split(".")[-1])
    else:
        origin_dtype_str = normalize_promoted_dtype(str(np.asarray(self).dtype))

    self = to_float32(self)
    weight = to_float32(weight)
    if bias is not None:
        bias = to_float32(bias)

    tbc_self_shape = tuple(self.shape)
    tbc_weight_shape = tuple(weight.shape)

    if weight.dim() == 3:
        weight = weight.permute(2, 1, 0).contiguous()

    if self.dim() == 3:
        self = self.permute(1, 2, 0).contiguous()

    input_dtype_str = normalize_promoted_dtype(str(self.dtype).split(".")[-1])
    if input_dtype_str == "float32":
        if cubeMathType in [1, 3]:
            self_np = simulate_hf32_precision(self.numpy().astype(np.float32))
            weight_np = simulate_hf32_precision(weight.numpy().astype(np.float32))
            self = torch.from_numpy(self_np)
            weight = torch.from_numpy(weight_np)
            if bias is not None:
                bias_np = simulate_hf32_precision(bias.numpy().astype(np.float32))
                bias = torch.from_numpy(bias_np)
        elif cubeMathType == 2:
            self = self.to(torch.float16).to(torch.float32)
            weight = weight.to(torch.float16).to(torch.float32)
            if bias is not None:
                bias = bias.to(torch.float16).to(torch.float32)

    use_fp16_conv = cubeMathType == 2 and origin_dtype_str in (
        "float32",
        "float16",
        "bfloat16",
    )
    if use_fp16_conv:
        # 与 aclnn 实现一致（CalcUseFp16PromoteType + CommonPreProcess/输出 Cast）：
        # input/weight/bias 全部 cast 到 fp16，fp16 卷积（fp16 累加），
        # 输出为 fp16，再 cast 回声明 dtype。
        self = self.to(torch.float16)
        weight = weight.to(torch.float16)
        if bias is not None:
            bias = bias.to(torch.float16)

    output_shapes = kwargs.get("tensor_view_shapes") or []
    output_shape = output_shapes[-1] if output_shapes else None
    if output_shape is None:
        h_in, n_in, _ = tbc_self_shape
        k_size, _, c_out = tbc_weight_shape
        output_shape = (h_in + 2 * pad - k_size + 1, n_in, c_out)
    if any(d == 0 for d in output_shape):
        out = torch.empty(tuple(int(d) for d in output_shape), dtype=torch.float32)
    elif self.shape[1] == 0:
        out = torch.zeros(tuple(int(d) for d in output_shape), dtype=torch.float32)
        if bias is not None:
            out = out + bias.to(torch.float32).reshape(1, 1, -1)
    else:
        out = torch.ops.aten.convolution(
            self, weight, bias, [1], [pad], [1], False, [0], 1
        )

        if out.dim() == 3:
            out = out.permute(2, 0, 1).contiguous()

    if use_fp16_conv:
        out = out.to(torch.float16)

    out_np = out.numpy().astype(np.float32)
    tensor_dtypes = kwargs.get("tensor_dtypes", [])
    if tensor_dtypes:
        out_dtype = tensor_dtypes[-1]
        if out_dtype in ("hifloat8", "float8_e4m3fn", "float8_e5m2"):
            import ml_dtypes

            np_dtype_map = {
                "hifloat8": _numpy_hifloat8(),
                "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
                "float8_e5m2": ml_dtypes.float8_e5m2,
            }
            np_dtype = np_dtype_map.get(out_dtype)
            if np_dtype is not None:
                out_np = out_np.astype(np_dtype)
                return out_np
        else:
            out_np = convert_output_dtype(out_np, out_dtype)

    return out_np


def aclnn_conv_depthwise2d_golden(
    self,
    weight,
    kernelSize: Union[int, List[int]] = None,
    bias=None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    out=None,
    cubeMathType: int = 0,
    **kwargs,
):
    """
    ACLNN API golden for aclnnConvDepthwise2d.
    Parameter names and order follow aclnn_convolution.h:
    aclnnConvDepthwise2dGetWorkspaceSize(self, weight, kernelSize, bias, stride,
                                          padding, dilation, out, cubeMathType)

    Depthwise convolution where groups = input_channels.
    Data types: FLOAT, FLOAT16, BFLOAT16, HIFLOAT8
    Formats: NCHW
    """

    def _np_to_torch(t):
        # hifloat8/bfloat16等扩展numpy dtype无法直接from_numpy, 先astype为float32
        if isinstance(t, np.ndarray):
            if t.dtype in (np.float32, np.float16):
                return torch.from_numpy(t)
            return torch.from_numpy(t.astype(np.float32))
        return t

    # 记录原始输入dtype(转torch/float32之前), 供cubeMathType精度模拟分支判断
    if isinstance(self, np.ndarray):
        input_dtype_str = str(self.dtype)
    elif isinstance(self, torch.Tensor):
        input_dtype_str = str(self.dtype)
    else:
        input_dtype_str = ""
    input_dtype_str = normalize_promoted_dtype(input_dtype_str.split(".")[-1])

    self = _np_to_torch(self)
    weight = _np_to_torch(weight)
    if bias is not None:
        bias = _np_to_torch(bias)

    self = to_float32(self)
    weight = to_float32(weight)
    if bias is not None:
        bias = to_float32(bias)

    if input_dtype_str == "float32":
        if cubeMathType in [1, 3]:
            self_np = simulate_hf32_precision(self.numpy().astype(np.float32))
            weight_np = simulate_hf32_precision(weight.numpy().astype(np.float32))
            self = torch.from_numpy(self_np)
            weight = torch.from_numpy(weight_np)
            if bias is not None:
                bias_np = simulate_hf32_precision(bias.numpy().astype(np.float32))
                bias = torch.from_numpy(bias_np)
        elif cubeMathType == 2:
            self = self.to(torch.float16).to(torch.float32)
            weight = weight.to(torch.float16).to(torch.float32)
            if bias is not None:
                bias = bias.to(torch.float16).to(torch.float32)

    use_fp16_conv = cubeMathType == 2 and input_dtype_str in (
        "float32",
        "float16",
        "bfloat16",
    )
    if use_fp16_conv:
        # 与 aclnn 实现一致（CalcUseFp16PromoteType + CommonPreProcess/输出 Cast）：
        # input/weight/bias 全部 cast 到 fp16，fp16 卷积（fp16 累加），
        # 输出为 fp16，再 cast 回声明 dtype。
        self = self.to(torch.float16)
        weight = weight.to(torch.float16)
        if bias is not None:
            bias = bias.to(torch.float16)

    groups = self.shape[1]

    stride = ensure_list(stride, 2)
    padding = ensure_list(padding, 2)
    dilation = ensure_list(dilation, 2)

    output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
    output_shapes = kwargs.get("tensor_view_shapes") or []
    output_shape = output_shapes[output_tensor_index] if output_shapes else None
    if output_shape is None:
        output_shape = _conv_output_shape(
            tuple(self.shape), tuple(weight.shape), stride, padding, dilation, False, 0
        )
    if any(d == 0 for d in output_shape):
        out = torch.empty(tuple(int(d) for d in output_shape), dtype=torch.float32)
    else:
        out = torch.ops.aten.convolution(
            self, weight, bias, stride, padding, dilation, False, [0, 0], groups
        )
    if use_fp16_conv:
        out = out.to(torch.float16)

    output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
    output_dtype = kwargs.get("tensor_dtypes")[output_tensor_index]
    if output_dtype == "hifloat8":
        out = out.numpy().astype(_numpy_hifloat8(), copy=False)
    else:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        target_dtype = dtype_map.get(output_dtype, torch.bfloat16)
        out = out.to(target_dtype)

    return out


def aclnn_quant_conv_golden(
    x,
    weight,
    bias=None,
    scale=None,
    offset=None,
    stride=1,
    padding=0,
    dilation=1,
    transposed=False,
    outputPadding=0,
    groups=1,
    offsetx=0,
    roundMode="",
    output=None,
    output_dtype=None,
    **kwargs,
):
    import torch.nn.functional as F

    x_shape = x.shape if isinstance(x, torch.Tensor) or hasattr(x, "shape") else None
    w_shape = (
        weight.shape
        if isinstance(weight, torch.Tensor) or hasattr(weight, "shape")
        else None
    )
    conv_dim = get_conv_dim(x_shape, w_shape)

    x_np = to_float32(x)
    w_np = to_float32(weight)
    x_calc = x_np.numpy() if isinstance(x_np, torch.Tensor) else x_np
    w_calc = w_np.numpy() if isinstance(w_np, torch.Tensor) else w_np

    scale_np = (
        decode_scale_tensor(scale)
        if scale is not None
        else np.ones(w_calc.shape[0], dtype=np.float32)
    )

    bias_np = None
    if bias is not None and not isinstance(bias, (int, float)):
        bias_np = to_float32(bias)
    if bias_np is not None and isinstance(bias_np, torch.Tensor):
        bias_np = bias_np.numpy()

    strides = ensure_list(stride, conv_dim)
    dilations_list = ensure_list(dilation, conv_dim)
    pads = padding

    if conv_dim == 3:
        if isinstance(pads, (list, tuple)):
            if len(pads) == 6:
                pad_front, pad_back = pads[0], pads[1]
                pad_top, pad_bottom = pads[2], pads[3]
                pad_left, pad_right = pads[4], pads[5]
            elif len(pads) == 3:
                pad_front = pad_back = pads[0]
                pad_top = pad_bottom = pads[1]
                pad_left = pad_right = pads[2]
            else:
                pad_val = int(pads[0])
                pad_front = pad_back = pad_top = pad_bottom = pad_left = pad_right = (
                    pad_val
                )
        else:
            pad_val = int(pads)
            pad_front = pad_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    else:
        if isinstance(pads, (list, tuple)):
            if len(pads) == 4:
                pad_top, pad_bottom = pads[0], pads[1]
                pad_left, pad_right = pads[2], pads[3]
            elif len(pads) == 2:
                pad_top = pad_bottom = pads[0]
                pad_left = pad_right = pads[1]
            else:
                pad_val = int(pads[0])
                pad_top = pad_bottom = pad_left = pad_right = pad_val
        else:
            pad_val = int(pads)
            pad_top = pad_bottom = pad_left = pad_right = pad_val

    x_torch = (
        torch.from_numpy(x_calc.astype(np.float32))
        if x_calc.dtype != np.float32
        else torch.from_numpy(x_calc)
    )
    w_torch = (
        torch.from_numpy(w_calc.astype(np.float32))
        if w_calc.dtype != np.float32
        else torch.from_numpy(w_calc)
    )

    if conv_dim == 3:
        pad_needed = any(
            p > 0
            for p in (pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right)
        )
    else:
        pad_needed = any(p > 0 for p in (pad_top, pad_bottom, pad_left, pad_right))

    if pad_needed:
        pad_value = float(offsetx) if offsetx != 0 else 0.0
        if conv_dim == 3:
            x_torch = F.pad(
                x_torch,
                (pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_back),
                "constant",
                pad_value,
            )
        else:
            x_torch = F.pad(
                x_torch,
                (pad_left, pad_right, pad_top, pad_bottom),
                "constant",
                pad_value,
            )

    bias_torch = None

    out = torch.ops.aten.convolution(
        x_torch,
        w_torch,
        bias_torch,
        strides,
        [0] * conv_dim,
        dilations_list,
        False,
        [0] * conv_dim,
        groups,
    )

    out_np = out.numpy()

    orig_x_dtype = (
        str(x.dtype).split(".")[-1]
        if isinstance(x, torch.Tensor)
        else (str(getattr(x, "dtype", "")))
    )
    # aclnnQuantConvolution的offset输入当前为"暂不支持", 宿主侧L0调用未传递offset张量,
    # 设备侧不参与计算; golden跟随API现状, 不应用offset
    offset_np = None

    bias_is_quantized = False
    if bias is not None and not isinstance(bias, (int, float)):
        if isinstance(bias, torch.Tensor):
            bias_is_quantized = bias.dtype in (torch.int32, torch.int64)
        elif isinstance(bias, np.ndarray):
            bias_is_quantized = bias.dtype in (np.int32, np.int64)

    if orig_x_dtype == "int8":
        if bias_is_quantized:
            if bias_np is not None:
                bias_shape = (1, bias_np.shape[0]) + (1,) * conv_dim
                out_np = out_np + bias_np.reshape(bias_shape)
            if scale_np is not None:
                scale_shape = (1, scale_np.shape[0]) + (1,) * conv_dim
                out_np = out_np * scale_np.reshape(scale_shape)
        else:
            if scale_np is not None:
                scale_shape = (1, scale_np.shape[0]) + (1,) * conv_dim
                out_np = out_np * scale_np.reshape(scale_shape)
            if bias_np is not None:
                bias_shape = (1, bias_np.shape[0]) + (1,) * conv_dim
                out_np = out_np + bias_np.reshape(bias_shape)
    else:
        if bias_np is not None:
            bias_shape = (1, bias_np.shape[0]) + (1,) * conv_dim
            out_np = out_np + bias_np.reshape(bias_shape)
        if scale_np is not None:
            scale_shape = (1, scale_np.shape[0]) + (1,) * conv_dim
            out_np = out_np * scale_np.reshape(scale_shape)

    if offset_np is not None:
        offset_shape = (1, offset_np.shape[0]) + (1,) * conv_dim
        out_np = out_np + offset_np.reshape(offset_shape)

    resolved_dtype = output_dtype
    if resolved_dtype is None:
        tensor_dtypes = kwargs.get("tensor_dtypes", None)
        if tensor_dtypes is not None and not isinstance(tensor_dtypes, str):
            output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
            resolved_dtype = tensor_dtypes[output_tensor_index]
        else:
            resolved_dtype = tensor_dtypes

    pre_round_dtypes = {"float16", "bfloat16"}
    np_float8_dtypes = {"hifloat8", "float8_e4m3fn", "float8_e5m2"}
    dtype_name = (
        resolved_dtype
        if isinstance(resolved_dtype, str)
        else str(resolved_dtype).split(".")[-1]
        if isinstance(resolved_dtype, torch.dtype)
        else None
    )
    if dtype_name in pre_round_dtypes:
        out_np = out_np.astype(np.float32)
        if dtype_name == "float16":
            out_np = out_np.astype(np.float16)
        elif dtype_name == "bfloat16":
            try:
                import ml_dtypes

                out_np = out_np.astype(ml_dtypes.bfloat16)
            except ImportError:
                out_np = out_np.astype(np.float32)
        return out_np

    if dtype_name in np_float8_dtypes:
        import ml_dtypes

        np_dtype_map = {
            "hifloat8": _numpy_hifloat8(),
            "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
            "float8_e5m2": ml_dtypes.float8_e5m2,
        }
        np_dtype = np_dtype_map.get(dtype_name)
        if np_dtype is not None:
            out_np = out_np.astype(np_dtype)
            return out_np

    return convert_output_dtype(out_np, resolved_dtype)


def torch_npu_quant_conv2d_golden(
    x,
    weight,
    scale,
    strides=1,
    pads=0,
    dilations=1,
    groups=1,
    offset_x=0,
    round_mode="rint",
    output_dtype=None,
    bias=None,
    offset=None,
    input_dtype=None,
    weight_dtype=None,
    **kwargs,
):
    """
    E2E golden for torch_npu.npu_quant_conv2d.
    Wrapper that adapts torch_npu API to aclnn_quant_conv_golden.
    """
    result = aclnn_quant_conv_golden(
        x=x,
        weight=weight,
        bias=bias,
        scale=scale,
        offset=offset,
        stride=strides,
        padding=pads,
        dilation=dilations,
        transposed=False,
        outputPadding=[0, 0],
        groups=groups,
        offsetx=offset_x,
        roundMode=round_mode,
        output=None,
        output_dtype=output_dtype,
        **kwargs,
    )
    if isinstance(result, np.ndarray):
        try:
            t = torch.from_numpy(np.ascontiguousarray(result.copy()))
            if t.dtype == torch.int8:
                t = t.view(torch.uint8)
            result = t
        except TypeError:
            raw = np.ascontiguousarray(result.copy()).view(np.uint8)
            t = torch.from_numpy(raw.copy())
            if result.dtype.itemsize > 1:
                t = t.view(torch.bfloat16)
            result = t
    elif isinstance(result, torch.Tensor) and not result.is_contiguous():
        result = result.contiguous()
    return result


def torch_conv1d_golden(
    input,
    weight,
    bias=None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    **kwargs,
):
    """
    Golden for torch.conv1d / torch.nn.functional.conv1d.
    """
    return aten_convolution_golden(
        input, weight, bias, stride, padding, dilation, groups=groups, **kwargs
    )


def torch_conv2d_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int], str] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    groups: int = 1,
    **kwargs,
):
    """
    Golden for torch.conv2d / torch.nn.functional.conv2d.
    """
    if isinstance(padding, str) and padding == "same":
        import torch.nn.functional as F

        input = (
            to_float32(input)
            if isinstance(input, torch.Tensor)
            else torch.from_numpy(input.astype(np.float32))
        )
        weight = (
            to_float32(weight)
            if isinstance(weight, torch.Tensor)
            else torch.from_numpy(weight.astype(np.float32))
        )
        if bias is not None:
            bias = (
                to_float32(bias)
                if isinstance(bias, torch.Tensor)
                else torch.from_numpy(bias.astype(np.float32))
            )
        return F.conv2d(
            input,
            weight,
            bias=bias,
            stride=stride,
            padding="same",
            dilation=dilation,
            groups=groups,
        )

    return aten_convolution_golden(
        input, weight, bias, stride, padding, dilation, groups=groups, **kwargs
    )


def torch_conv3d_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int], str] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    groups: int = 1,
    **kwargs,
):
    """
    Golden for torch.conv3d / torch.nn.functional.conv3d.
    """
    if isinstance(padding, str) and padding == "same":
        import torch.nn.functional as F

        input = (
            to_float32(input)
            if isinstance(input, torch.Tensor)
            else torch.from_numpy(input.astype(np.float32))
        )
        weight = (
            to_float32(weight)
            if isinstance(weight, torch.Tensor)
            else torch.from_numpy(weight.astype(np.float32))
        )
        if bias is not None:
            bias = (
                to_float32(bias)
                if isinstance(bias, torch.Tensor)
                else torch.from_numpy(bias.astype(np.float32))
            )
        return F.conv3d(
            input,
            weight,
            bias=bias,
            stride=stride,
            padding="same",
            dilation=dilation,
            groups=groups,
        )

    return aten_convolution_golden(
        input, weight, bias, stride, padding, dilation, groups=groups, **kwargs
    )


def aten_convolution_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    transposed: bool = False,
    output_padding: Union[int, List[int]] = 0,
    groups: int = 1,
    cubeMathType: Optional[int] = None,
    benchmark: bool = False,
    deterministic: bool = False,
    cudnn_allow_tf32: bool = True,
    enable_hf32: bool = False,
    **kwargs,
):
    """
    Golden for torch.ops.aten.convolution.
    Supports 1D, 2D, 3D convolutions.

    cubeMathType 优先级：
      1. 用例属性（attributes 的 CubeMathType / cubeMathType，经参数或 **kwargs 透传）——TTK 会按该值
         设置设备精度模式，golden 必须按同一档位模拟，否则口径不一致会导致 e2e 假失败；
      2. 未携带时保持历史行为：fp32 输入按 1（HF32），其它按 0。
    """
    orig_dtype = None
    if isinstance(input, torch.Tensor):
        orig_dtype = input.dtype
    # TTK Promote 会把 float32 无损升为 float64（见 normalize_promoted_dtype）。
    # 默认档位与 must_keep_origin_dtype 两处 fp32 判定统一使用归一化后的声明 dtype。
    decl_dtype = torch.float32 if orig_dtype == torch.float64 else orig_dtype

    _case_cube_math_type = cubeMathType
    if _case_cube_math_type is None:
        _case_cube_math_type = kwargs.get(
            "CubeMathType", kwargs.get("cubeMathType", None)
        )
    if _case_cube_math_type is None:
        cubeMathType = 0
        if isinstance(input, torch.Tensor) and decl_dtype == torch.float32:
            cubeMathType = 1
    else:
        try:
            cubeMathType = int(_case_cube_math_type)
        except (TypeError, ValueError):
            logging.warning(
                "[golden] invalid CubeMathType %r (expect int 0-4); fallback to 0. "
                "Device side follows the CSV value, mismatch may cause false failure.",
                _case_cube_math_type,
            )
            cubeMathType = 0

    input_shape = (
        input.shape
        if isinstance(input, torch.Tensor) or hasattr(input, "shape")
        else None
    )
    weight_shape = (
        weight.shape
        if isinstance(weight, torch.Tensor) or hasattr(weight, "shape")
        else None
    )
    conv_dim = get_conv_dim(input_shape, weight_shape)

    if enable_hf32 and _case_cube_math_type is None:
        # enable_hf32 为旧接口的显式开关，仅作为用例未声明档位时的兜底；
        # 用例已声明 CubeMathType 时以其为准，避免 golden 档位与设备侧
        # setup_cube_math_type 设置的口径不一致。
        cubeMathType = 1

    if (
        cubeMathType == 1
        and input_shape is not None
        and weight_shape is not None
        and not transposed
    ):
        spatial_dims = input_shape[2:]
        kernel_dims = weight_shape[2:]
        all_unit = all(d == 1 for d in spatial_dims) and all(
            d == 1 for d in kernel_dims
        )
        if all_unit:
            cubeMathType = 0

    if transposed and _case_cube_math_type is None:
        # 用例未声明 cubeMathType 时保持历史行为（transposed 不模拟精度档）；
        # 已声明则尊重声明值透传，与 aclnn golden / backward golden 口径一致
        # （否则同一 transposed 用例在不同 golden 下自相矛盾）。
        cubeMathType = 0

    # torch_npu eager 对非 fp32 输入按 must_keep_origin_dtype 注入、不触发降精度；
    # 与 aclnn 直调路径口径不同（后者按用例 cubeMathType 真实降精度），需显式告知
    # _compute_conv_forward 以免在转置 + cmt2 场景多引入一次 FP16 中间舍入。
    must_keep_origin_dtype = decl_dtype is not None and decl_dtype != torch.float32

    out = _compute_conv_forward(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        conv_dim,
        transposed,
        output_padding,
        cubeMathType=cubeMathType,
        must_keep_origin_dtype=must_keep_origin_dtype,
    )

    if (
        orig_dtype is not None
        and isinstance(out, torch.Tensor)
        and out.dtype != orig_dtype
    ):
        out = out.to(orig_dtype)

    return out


_FP8_COMPARE_DTYPES = ("float8_e5m2", "float8_e4m3fn", "float8_e8m0", "hifloat8")


def _upcast_fp8_for_compare(arr):
    dtype = getattr(arr, "dtype", None)
    if dtype is None:
        return arr
    dtype_name = getattr(dtype, "name", None)
    if dtype_name is not None:
        if dtype_name in _FP8_COMPARE_DTYPES:
            return arr.astype("float32")
        return arr
    dtype_str = str(dtype)
    if any(t in dtype_str for t in _FP8_COMPARE_DTYPES):
        return arr.float()
    return arr


class AclnnConvolutionSpec:
    """pre_compare hook: upcast fp8/hifloat8 arrays to float32 (lossless).

    numpy<2 raises DTypePromotionError inside np.isclose on fp8 arrays
    (fp8 has no promotion with python scalars), which crashes the stock
    TTK close-compare on fp8 outputs. Upcast output and golden sides
    before the standard compare; other dtypes pass through unchanged.
    """

    @staticmethod
    def pre_compare(*arrays, **kwargs):
        return [_upcast_fp8_for_compare(arr) for arr in arrays]


class AclnnQuantConvolutionSpec(AclnnConvolutionSpec):
    """aclnnQuantConvolution shares the fp8 upcast pre_compare hook."""


__spec__ = {
    "aclnnConvolution": "AclnnConvolutionSpec",
    "aclnnQuantConvolution": "AclnnQuantConvolutionSpec",
}
