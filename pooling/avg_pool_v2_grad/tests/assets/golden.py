#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""AvgPoolV2Grad golden for kernel/GEIR, ACLNN and torch E2E paths.

Kernel golden follows the original TTK golden semantics (issue #1) aligned with
the arch35 kernel, with the NumPy branch accelerated by accum-over-output-windows:
- CALCULATED/global and pads reducible to 2-tuple: torch.ops.aten.avg_pool2d_backward;
- asymmetric 4 pads / SAME / VALID: NumPy reference with the kernel divisor rules.

Third-party (cross_check) uses the original torch interface. The GPU original
interface aten.avg_pool2d_backward only accepts symmetric (padH, padW); cases
whose effective padding is asymmetric (CALCULATED asymmetric 4 pads, or SAME
deriving top!=bottom / left!=right) cannot be computed there and should use
two-party comparison instead of cross_check.
"""

import ast

import numpy as np

__spec__ = {
    "avg_pool_v2_grad": "AvgPoolV2GradKernelSpec",
    "AvgPoolV2Grad": "AvgPoolV2GradKernelSpec",
    "aclnnAvgPool2dBackward": "AvgPoolV2GradAclnnSpec",
    "torch.ops.aten.avg_pool2d_backward": "AvgPoolV2GradTorchSpec",
    "torch.ops.aten.avg_pool2d_backward.default": "AvgPoolV2GradTorchSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _parse(value):
    if isinstance(value, str):
        text = value.strip()
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if text.lower() in ("true", "false"):
                return text.lower() == "true"
            return value
    return value


def _as_bool(value):
    value = _parse(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    return bool(value)


def _as_int(value, default=0):
    value = _parse(value)
    if value is None:
        return default
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _as_int_list(value, default=None):
    value = _parse(value)
    if value is None:
        return list(default) if default is not None else []
    if isinstance(value, (int, np.integer, bool)):
        return [int(value)]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(v) for v in value]
    return [int(value)]


def _shape_list(value):
    value = _parse(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [int(value)]
    return [int(v) for v in value]


def _shape_of(value):
    if hasattr(value, "shape"):
        return tuple(int(v) for v in value.shape)
    return tuple(int(v) for v in np.asarray(value).shape)


def _first(mapping, names, default=None):
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return default


def _hw_dims(data_format):
    """Spatial indices in 4-element ksize/strides: always 4D [N,C,H,W] / [N,H,W,C], even for 3D."""
    if data_format == "NCHW":
        return (2, 3)
    return (1, 2)


def _norm_spatial(values, data_format, default=None):
    vals = _as_int_list(values, default=default)
    if not vals:
        vals = list(default) if default is not None else []
    if len(vals) == 0:
        return (0, 0)
    if len(vals) == 1:
        return (vals[0], vals[0])
    if len(vals) == 2:
        return (vals[0], vals[1])
    if len(vals) == 4:
        h_dim, w_dim = _hw_dims(data_format)
        return (vals[h_dim], vals[w_dim])
    raise ValueError(f"unsupported spatial attr length: {len(vals)}")


def _norm_pair(values, default=None):
    vals = _as_int_list(values, default=default)
    if not vals:
        vals = list(default) if default is not None else [0, 0]
    if len(vals) == 1:
        return [vals[0], vals[0]]
    return [int(vals[0]), int(vals[1])]


def _norm_pads4(pads):
    vals = _as_int_list(pads, default=[0, 0, 0, 0])
    if len(vals) == 1:
        return [vals[0], vals[0], vals[0], vals[0]]
    if len(vals) == 2:
        return [vals[0], vals[0], vals[1], vals[1]]
    if len(vals) == 4:
        return vals
    return [0, 0, 0, 0]


def _to_numpy(value):
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _as_torch_tensor(value, device=None):
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value
    else:
        array = np.ascontiguousarray(_to_numpy(value))
        if str(array.dtype) == "bfloat16":
            tensor = torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
        else:
            tensor = torch.from_numpy(array)
    if device is not None and str(tensor.device) != str(device):
        tensor = tensor.to(device)
    return tensor


def compute_avg_pool_grad(
    input_shape, pads, ksize, strides, top_diff, divisor_override, count_include_pad
):
    """Accum-over-output-windows NumPy implementation of the original TTK algorithm.

    Semantics exactly match the original pixel-centric reference / SIMT kernel:
    pool_size for count_include_pad clips the window end to input + bottom/right pad.
    """
    N, C, H, W = (int(v) for v in input_shape)
    pad_h0, pad_h1, pad_w0, pad_w1 = (int(v) for v in pads)
    kernel_h, kernel_w = (int(v) for v in ksize)
    stride_h, stride_w = (int(v) for v in strides)
    top_diff = np.asarray(top_diff, dtype=np.float32)
    pooled_height, pooled_width = top_diff.shape[2], top_diff.shape[3]

    grad_input = np.zeros((N, C, H, W), dtype=np.float32)
    for ph in range(pooled_height):
        hstart_raw = ph * stride_h - pad_h0
        hend_raw = min(hstart_raw + kernel_h, H + pad_h1)
        hstart = max(hstart_raw, 0)
        hend = min(hend_raw, H)
        if hstart >= hend:
            continue
        for pw in range(pooled_width):
            wstart_raw = pw * stride_w - pad_w0
            wend_raw = min(wstart_raw + kernel_w, W + pad_w1)
            wstart = max(wstart_raw, 0)
            wend = min(wend_raw, W)
            if wstart >= wend:
                continue
            if divisor_override:
                divide_factor = int(divisor_override)
            elif count_include_pad:
                divide_factor = (hend_raw - hstart_raw) * (wend_raw - wstart_raw)
            else:
                divide_factor = (hend - hstart) * (wend - wstart)
            if divide_factor == 0:
                continue
            grad_input[:, :, hstart:hend, wstart:wend] += top_diff[
                :, :, ph : ph + 1, pw : pw + 1
            ] / float(divide_factor)
    return grad_input


def avg_pool_v2_grad_golden(
    orig_input_shape,
    input_grad,
    ksize,
    strides,
    padding_mode="CALCULATED",
    pads=(0, 0, 0, 0),
    data_format="NCHW",
    global_pooling=False,
    ceil_mode=False,
    exclusive=True,
    divisor_override=0,
    **kwargs,
):
    """Kernel golden for avg_pool_v2_grad (original TTK logic)."""
    del kwargs
    data_format = str(data_format or "NCHW").upper()
    if data_format not in ("NCHW", "NHWC"):
        raise ValueError("avg_pool_v2_grad only supports NCHW and NHWC")

    original_format = data_format
    ksize_pair = _norm_spatial(ksize, data_format)
    strides_pair = _norm_spatial(strides, data_format, default=ksize_pair)

    input_shape = _shape_list(orig_input_shape)
    grad_output = _to_numpy(input_grad)
    padding_mode = str(padding_mode or "CALCULATED").upper()
    global_pooling = _as_bool(global_pooling)
    ceil_mode = _as_bool(ceil_mode)
    exclusive = _as_bool(exclusive)
    divisor_override = _as_int(divisor_override, 0)

    # Format unification to NCHW (original golden keeps 4D for 3D input).
    if data_format == "NHWC":
        if len(input_shape) == 3:
            input_shape = [1, input_shape[2], input_shape[0], input_shape[1]]
            grad_output = np.expand_dims(grad_output, axis=0)
        else:
            input_shape = [
                input_shape[0],
                input_shape[3],
                input_shape[1],
                input_shape[2],
            ]
        grad_output = np.transpose(grad_output, (0, 3, 1, 2))
    else:
        if len(input_shape) == 3:
            input_shape = [1] + input_shape
            grad_output = np.expand_dims(grad_output, axis=0)

    output_grad_dtype = grad_output.dtype
    if str(output_grad_dtype) in ("bfloat16", "float16"):
        grad_output = grad_output.astype(np.float32)

    # Keep original branch representation: 2-tuple for torch, 4-tuple for numpy.
    pads_list = _as_int_list(pads, default=[0, 0, 0, 0])
    if len(pads_list) == 1:
        pads_repr = (pads_list[0], pads_list[0])
    elif (
        len(pads_list) == 4
        and pads_list[0] == pads_list[1]
        and pads_list[2] == pads_list[3]
    ):
        pads_repr = (pads_list[0], pads_list[2])
    else:
        pads_repr = pads_list

    ksize_h, ksize_w = ksize_pair
    stride_h, stride_w = strides_pair
    if global_pooling:
        ksize_h, ksize_w = input_shape[2], input_shape[3]
        stride_h, stride_w = ksize_h, ksize_w
        pads_repr = (0, 0)

    if padding_mode == "CALCULATED" or global_pooling:
        import torch

        grad_output_torch = torch.tensor(grad_output)
        input_torch = torch.ones(input_shape, dtype=grad_output_torch.dtype)
        if len(pads_repr) == 2:
            grad_input = torch.ops.aten.avg_pool2d_backward(
                grad_output_torch,
                input_torch,
                (int(ksize_h), int(ksize_w)),
                (int(stride_h), int(stride_w)),
                (int(pads_repr[0]), int(pads_repr[1])),
                bool(ceil_mode),
                not exclusive,
                divisor_override if divisor_override != 0 else None,
            )
            grad_input = grad_input.numpy().astype(output_grad_dtype)
        else:
            grad_input = compute_avg_pool_grad(
                input_shape,
                pads_repr,
                (ksize_h, ksize_w),
                (stride_h, stride_w),
                grad_output,
                divisor_override,
                not exclusive,
            )
            grad_input = grad_input.astype(output_grad_dtype)
    else:
        grad_shape = grad_output.shape
        if padding_mode == "SAME":
            h_pad_need = max(
                0, (grad_shape[2] - 1) * stride_h + ksize_h - input_shape[2]
            )
            top_pad = h_pad_need // 2
            bottom_pad = h_pad_need - top_pad
            w_pad_need = max(
                0, (grad_shape[3] - 1) * stride_w + ksize_w - input_shape[3]
            )
            left_pad = w_pad_need // 2
            right_pad = w_pad_need - left_pad
            pads_repr = [top_pad, bottom_pad, left_pad, right_pad]
        else:
            pads_repr = [0, 0, 0, 0]
        grad_input = compute_avg_pool_grad(
            input_shape,
            pads_repr,
            (ksize_h, ksize_w),
            (stride_h, stride_w),
            grad_output,
            divisor_override,
            not exclusive,
        )
        grad_input = grad_input.astype(output_grad_dtype)

    if original_format == "NHWC":
        grad_input = np.transpose(grad_input, (0, 2, 3, 1))
    return grad_input


def _kernel_spec_golden(orig_input_shape, input_grad, **kwargs):
    return [avg_pool_v2_grad_golden(orig_input_shape, input_grad, **kwargs)]


def _aten_avg_pool2d_backward(
    grad_t,
    self_shape,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    promote=True,
):
    """Call the original torch interface; GPU third_party keeps native precision."""
    import torch

    orig_dtype = grad_t.dtype
    self_shape = tuple(int(v) for v in self_shape)
    if promote and orig_dtype in (torch.float16, torch.bfloat16):
        work_dtype = torch.float32
    else:
        work_dtype = orig_dtype
    grad_work = grad_t.to(work_dtype) if grad_t.dtype != work_dtype else grad_t
    self_work = torch.ones(self_shape, dtype=work_dtype, device=grad_t.device)
    k = _norm_pair(kernel_size, default=(1, 1))
    s = _norm_pair(stride, default=k)
    p = _norm_pair(padding, default=(0, 0))
    div = None if not divisor_override else int(divisor_override)
    res = torch.ops.aten.avg_pool2d_backward(
        grad_work,
        self_work,
        [int(k[0]), int(k[1])],
        [int(s[0]), int(s[1])],
        [int(p[0]), int(p[1])],
        bool(ceil_mode),
        bool(count_include_pad),
        div,
    )
    if res.dtype != orig_dtype:
        res = res.to(orig_dtype)
    return res


class _TorchAvgPoolV2GradKernelThirdParty:
    """Kernel-path third_party via original torch.ops.aten.avg_pool2d_backward.

    All attribute parsing/preparation happens in __init__; __call__ only runs
    the computation on the received tensors. GPU original interface cannot
    express asymmetric padding (CALCULATED with top!=bottom or left!=right, or
    SAME deriving asymmetric pads); those cases must use two-party comparison
    instead of cross_check.
    """

    def __init__(self, orig_input_shape=None, input_grad=None, **kwargs):
        orig_shape_val = (
            orig_input_shape
            if orig_input_shape is not None
            else _first(kwargs, ("orig_input_shape",))
        )
        grad_val = (
            input_grad
            if input_grad is not None
            else _first(kwargs, ("input_grad", "grad_output"))
        )
        orig_shape = _shape_list(orig_shape_val)
        data_format = str(_first(kwargs, ("data_format",), "NCHW")).upper()
        if data_format not in ("NCHW", "NHWC"):
            raise ValueError("avg_pool_v2_grad only supports NCHW and NHWC")
        orig_rank = len(orig_shape)
        ksize_pair = _norm_spatial(
            _first(kwargs, ("ksize", "kernel_size")), data_format
        )
        strides_pair = _norm_spatial(
            _first(kwargs, ("strides", "stride")), data_format, default=ksize_pair
        )
        padding_mode = str(_first(kwargs, ("padding_mode",), "CALCULATED")).upper()
        global_pooling = _as_bool(_first(kwargs, ("global_pooling",), False))
        ceil_mode = _as_bool(_first(kwargs, ("ceil_mode",), False))
        exclusive = _as_bool(_first(kwargs, ("exclusive",), True))
        divisor_override = _as_int(_first(kwargs, ("divisor_override",), 0), 0)

        if data_format == "NHWC":
            if orig_rank == 3:
                input_shape_4d = [1, orig_shape[2], orig_shape[0], orig_shape[1]]
                grad_h, grad_w = int(grad_val.shape[0]), int(grad_val.shape[1])
            else:
                input_shape_4d = [
                    orig_shape[0],
                    orig_shape[3],
                    orig_shape[1],
                    orig_shape[2],
                ]
                grad_h, grad_w = int(grad_val.shape[1]), int(grad_val.shape[2])
        else:
            if orig_rank == 3:
                input_shape_4d = [1] + orig_shape
                grad_h, grad_w = int(grad_val.shape[1]), int(grad_val.shape[2])
            else:
                input_shape_4d = list(orig_shape)
                grad_h, grad_w = int(grad_val.shape[2]), int(grad_val.shape[3])

        ksize_h, ksize_w = ksize_pair
        stride_h, stride_w = strides_pair
        pads4 = _norm_pads4(_first(kwargs, ("pads", "padding"), (0, 0, 0, 0)))
        if global_pooling:
            ksize_h, ksize_w = input_shape_4d[2], input_shape_4d[3]
            stride_h, stride_w = ksize_h, ksize_w
            pads4 = [0, 0, 0, 0]
        elif padding_mode == "CALCULATED":
            pass
        elif padding_mode == "VALID":
            pads4 = [0, 0, 0, 0]
        elif padding_mode == "SAME":
            h_need = max(0, (grad_h - 1) * stride_h + ksize_h - input_shape_4d[2])
            top_pad = h_need // 2
            w_need = max(0, (grad_w - 1) * stride_w + ksize_w - input_shape_4d[3])
            left_pad = w_need // 2
            pads4 = [top_pad, h_need - top_pad, left_pad, w_need - left_pad]
        else:
            pads4 = [0, 0, 0, 0]
        top, bottom, left, right = pads4
        if top != bottom or left != right:
            raise RuntimeError(
                "torch.ops.aten.avg_pool2d_backward only supports symmetric padding; "
                "asymmetric padding from CALCULATED/SAME cannot be computed by the GPU "
                "original interface, use two-party comparison instead"
            )
        self._nhwc = data_format == "NHWC"
        self._input_shape_4d = input_shape_4d
        self._kernel_size = (ksize_h, ksize_w)
        self._stride = (stride_h, stride_w)
        self._padding = (top, left)
        self._ceil_mode = ceil_mode if padding_mode == "CALCULATED" else False
        self._count_include_pad = not exclusive
        self._divisor_override = divisor_override

    def __call__(self, orig_input_shape, input_grad, **kwargs):
        del orig_input_shape, kwargs
        grad = _as_torch_tensor(input_grad)
        if self._nhwc:
            if grad.ndim == 3:
                grad_nchw = grad.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
            else:
                grad_nchw = grad.permute(0, 3, 1, 2).contiguous()
        else:
            grad_nchw = (
                grad.unsqueeze(0).contiguous() if grad.ndim == 3 else grad.contiguous()
            )
        res = _aten_avg_pool2d_backward(
            grad_nchw,
            self._input_shape_4d,
            self._kernel_size,
            self._stride,
            self._padding,
            self._ceil_mode,
            self._count_include_pad,
            self._divisor_override,
            promote=False,
        )
        if self._nhwc:
            res = res.permute(0, 2, 3, 1).contiguous()
        return [res]


def _aclnn_compute(
    grad_output,
    self_shape,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    promote=True,
):
    import torch

    grad = _as_torch_tensor(grad_output)
    res = _aten_avg_pool2d_backward(
        grad,
        self_shape,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        promote=promote,
    )
    if isinstance(grad_output, torch.Tensor):
        return res.to(grad_output.dtype)
    return res.detach().cpu().numpy().astype(np.asarray(grad_output).dtype)


def _aclnn_torch_args(
    grad_output,
    self_t,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    promote=True,
):
    self_shape = _shape_of(self_t)
    k = _norm_pair(kernel_size, default=(1, 1))
    s = _norm_pair(stride, default=k)
    p = _norm_pair(padding, default=(0, 0))
    return _aclnn_compute(
        grad_output,
        self_shape,
        k,
        s,
        p,
        ceil_mode,
        count_include_pad,
        divisor_override,
        promote=promote,
    )


def aclnn_avg_pool2d_backward_golden(
    grad_output,
    self_t,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    cube_math_type=None,
    output_t=None,
    **kwargs,
):
    """ACLNN golden for aclnnAvgPool2dBackward via original torch interface."""
    del cube_math_type, output_t, kwargs
    count_include_pad = _as_bool(count_include_pad)
    divisor_override = _as_int(divisor_override, 0)
    result = _aclnn_torch_args(
        grad_output,
        self_t,
        kernel_size,
        stride,
        padding,
        _as_bool(ceil_mode),
        count_include_pad,
        divisor_override,
    )
    return [result]


class _TorchAvgPool2dBackwardAclnnThirdParty:
    """ACLNN-path third_party via original torch.ops.aten.avg_pool2d_backward.

    Attribute parsing/preparation happens in __init__; __call__ only computes.
    """

    def __init__(self, *inputs, **kwargs):
        self_val = inputs[1] if len(inputs) > 1 else _first(kwargs, ("self", "self_t"))
        if self_val is None:
            raise ValueError("aclnnAvgPool2dBackward third_party requires self input")
        self._self_shape = _shape_of(self_val)
        k = _norm_pair(
            _first(kwargs, ("kernelSize", "kernel_size", "ksize")), default=(1, 1)
        )
        self._kernel_size = k
        self._stride = _norm_pair(_first(kwargs, ("stride", "strides")), default=k)
        self._padding = _norm_pair(
            _first(kwargs, ("padding", "pads"), (0, 0)), default=(0, 0)
        )
        self._ceil_mode = _as_bool(_first(kwargs, ("ceilMode", "ceil_mode"), False))
        self._count_include_pad = _as_bool(
            _first(kwargs, ("countIncludePad", "count_include_pad"), True)
        )
        self._divisor_override = _as_int(
            _first(kwargs, ("divisorOverride", "divisor_override"), 0), 0
        )

    def __call__(self, *inputs, **kwargs):
        del kwargs
        return [
            _aclnn_compute(
                inputs[0],
                self._self_shape,
                self._kernel_size,
                self._stride,
                self._padding,
                self._ceil_mode,
                self._count_include_pad,
                self._divisor_override,
                promote=False,
            )
        ]


def torch_avg_pool2d_backward_golden(
    grad_output=None,
    self_t=None,
    kernel_size=None,
    stride=None,
    padding=None,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
    **kwargs,
):
    """Torch E2E golden using the original aten.avg_pool2d_backward interface."""
    import torch

    if grad_output is None:
        grad_output = kwargs.get("grad_output", kwargs.get("gradOutput"))
    if self_t is None:
        self_t = kwargs.get("self_t", kwargs.get("self"))
    grad = _as_torch_tensor(grad_output)
    self_ = _as_torch_tensor(self_t)
    k = _norm_pair(kernel_size, default=(1, 1))
    s = _norm_pair(stride, default=k)
    p = _norm_pair(padding, default=(0, 0))
    div = None if divisor_override in (None, 0) else int(divisor_override)
    res = _aten_avg_pool2d_backward(
        grad,
        tuple(int(v) for v in self_.shape),
        k,
        s,
        p,
        _as_bool(ceil_mode),
        _as_bool(count_include_pad),
        div,
    )
    if isinstance(grad_output, torch.Tensor) or isinstance(self_t, torch.Tensor):
        return [res]
    return [res.detach().cpu().numpy().astype(np.asarray(grad_output).dtype)]


class _TorchAvgPool2dBackwardGpuThirdParty:
    """Torch E2E-path third_party via original torch.ops.aten.avg_pool2d_backward.

    Attribute parsing/preparation happens in __init__; __call__ only computes.
    """

    def __init__(self, *inputs, **kwargs):
        self_val = inputs[1] if len(inputs) > 1 else _first(kwargs, ("self", "self_t"))
        if self_val is None:
            raise ValueError(
                "torch avg_pool2d_backward third_party requires self input"
            )
        self._self_shape = _shape_of(self_val)
        k = _norm_pair(
            _first(kwargs, ("kernel_size", "kernelSize", "ksize")), default=(1, 1)
        )
        self._kernel_size = k
        self._stride = _norm_pair(_first(kwargs, ("stride", "strides")), default=k)
        self._padding = _norm_pair(
            _first(kwargs, ("padding", "pads"), (0, 0)), default=(0, 0)
        )
        self._ceil_mode = _as_bool(_first(kwargs, ("ceil_mode", "ceilMode"), False))
        self._count_include_pad = _as_bool(
            _first(kwargs, ("count_include_pad", "countIncludePad"), True)
        )
        div = _first(kwargs, ("divisor_override", "divisorOverride"), None)
        self._divisor_override = None if div in (None, 0) else int(div)

    def __call__(self, *inputs, **kwargs):
        del kwargs
        grad = _as_torch_tensor(inputs[0])
        res = _aten_avg_pool2d_backward(
            grad,
            self._self_shape,
            self._kernel_size,
            self._stride,
            self._padding,
            self._ceil_mode,
            self._count_include_pad,
            self._divisor_override,
            promote=False,
        )
        return [res]


class AvgPoolV2GradKernelSpec:
    golden = staticmethod(_kernel_spec_golden)
    third_party = {"torch": _TorchAvgPoolV2GradKernelThirdParty}
    tolerance = _TOLERANCE


class AvgPoolV2GradAclnnSpec:
    golden = staticmethod(aclnn_avg_pool2d_backward_golden)
    third_party = {"torch": _TorchAvgPool2dBackwardAclnnThirdParty}
    tolerance = _TOLERANCE


class AvgPoolV2GradTorchSpec:
    golden = staticmethod(torch_avg_pool2d_backward_golden)
    third_party = {"torch": _TorchAvgPool2dBackwardGpuThirdParty}
    tolerance = _TOLERANCE
