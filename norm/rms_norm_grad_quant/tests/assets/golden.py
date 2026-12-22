#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU and GPU PyTorch references for RMSNorm backward followed by static quantization.

The primary CPU reference evaluates the documented derivatives in float64,
independently of the fused NPU implementation. Kernel and GEIR share the NumPy
TestSpec; ACLNN also accepts Torch inputs. The third_party PyTorch references
stay on the caller device (e.g. CUDA) in natural float32 precision for cross-check
and XPU golden validation. No NPU or test-framework import is required.
"""

import numpy as np

__spec__ = {
    "rms_norm_grad_quant": "RmsNormGradQuantTestSpec",
    "aclnnRmsNormGradQuant": "AclnnRmsNormGradQuantTestSpec",
    "torch_npu._npu_rms_norm_backward_quant": "NpuRmsNormBackwardQuantSpec",
}


def _as_float64(value):
    if hasattr(value, "detach"):
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", dtype=torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


def _as_torch_float32(value, device=None):
    import torch

    if isinstance(value, torch.Tensor):
        if device is not None:
            return value.to(device=device, dtype=torch.float32)
        return value.to(dtype=torch.float32)
    arr = np.asarray(value)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(arr))
    return tensor.to(device=device) if device is not None else tensor


def _first_dtype_item(seq):
    if not seq:
        return None
    item = seq[0]
    while isinstance(item, (list, tuple)):
        if not item:
            return None
        item = item[0]
    return item


def _resolve_dst_type(dst_type=None, output_dtypes=None, kwargs=None):
    candidate = dst_type
    if candidate is None and kwargs:
        if kwargs.get("dst_type") is not None:
            candidate = kwargs["dst_type"]
        else:
            candidate = _first_dtype_item(kwargs.get("original_output_dtypes"))
            if candidate is None:
                orig_tensors = kwargs.get("original_tensor_dtypes")
                if orig_tensors and len(orig_tensors) > 6:
                    candidate = orig_tensors[6]
    if candidate is None:
        candidate = _first_dtype_item(output_dtypes)
    if candidate is None and kwargs:
        declared = kwargs.get("tensor_dtypes")
        if declared and len(declared) > 6:
            candidate = declared[6]
        else:
            dx_out = kwargs.get("dx_out", kwargs.get("dxOut"))
            if dx_out is not None:
                candidate = getattr(dx_out, "dtype", None)
    if candidate is None:
        return 2
    if isinstance(candidate, (int, np.integer)):
        code = int(candidate)
        if code in (2, 34):
            return code
        raise ValueError(f"Unsupported dx dtype code: {code}; expected 2 or 34")
    name = str(candidate).lower().removeprefix("torch.").removeprefix("dt_")
    if name == "int8":
        return 2
    if name == "hifloat8":
        return 34
    raise ValueError(
        f"Unsupported dx dtype: {candidate}; expected int8(2) or hifloat8(34)"
    )


def _quantize(value, dst_type):
    if dst_type == 2:
        # INT8 uses round-to-nearest-even and saturates instead of wrapping.
        return np.clip(np.rint(value), -128, 127).astype(np.int8)
    if dst_type == 34:
        from en_dtypes import hifloat8

        # HIFLOAT8 is a floating-point cast, not an integer rounding operation.
        return np.clip(value, -32768.0, 32768.0).astype(hifloat8)
    raise ValueError(f"Unsupported dx dtype code: {dst_type}; expected 2 or 34")


def _torch_device_reference(
    dy,
    x,
    rstd,
    gamma,
    scales_x,
    offset_x=None,
    *,
    quant_mode="static",
    div_mode=True,
    dst_type=2,
):
    """Natural FP32 PyTorch reference executed on the input tensor device (CUDA when provided)."""
    if quant_mode is None:
        quant_mode = "static"
    if quant_mode != "static":
        raise ValueError("RmsNormGradQuant only supports static quantization")
    dst_code = _resolve_dst_type(dst_type=dst_type)

    x_shape, gamma_shape = tuple(x.shape), tuple(gamma.shape)
    rows, cols = int(np.prod(rstd.shape)), int(np.prod(gamma_shape))
    if rows == 0 or cols == 0:
        if dst_code == 2:
            empty_dx = np.empty(x_shape, dtype=np.int8)
        else:
            from en_dtypes import hifloat8

            empty_dx = np.empty(x_shape, dtype=hifloat8)
        return [empty_dx, np.zeros(gamma_shape, dtype=np.float32)]

    import torch

    device = None
    for tensor in (dy, x, rstd, gamma, scales_x):
        if isinstance(tensor, torch.Tensor) and tensor.device.type != "cpu":
            device = tensor.device
            break

    dy_f = _as_torch_float32(dy, device).reshape(rows, cols)
    x_f = _as_torch_float32(x, device).reshape(rows, cols)
    rstd_f = _as_torch_float32(rstd, device).reshape(rows, 1)
    gamma_f = _as_torch_float32(gamma, device).reshape(1, cols)
    scale_f = _as_torch_float32(scales_x, device).reshape(())

    if div_mode and float(scale_f.item()) == 0.0:
        raise ValueError("scales_x must be nonzero when div_mode is True")

    normalized_x = x_f * rstd_f
    weighted_dy = dy_f * gamma_f
    mean_term = torch.mean(weighted_dy * normalized_x, dim=1, keepdim=True)
    dx = (weighted_dy - normalized_x * mean_term) * rstd_f
    dgamma = torch.sum(dy_f * normalized_x, dim=0).reshape(gamma_shape)

    quantized = dx / scale_f if div_mode else dx * scale_f
    if offset_x is not None:
        offset_f = _as_torch_float32(offset_x, device).reshape(())
        quantized = quantized + offset_f
    quantized = quantized.reshape(x_shape)

    if dst_code == 2:
        dx_quant = torch.round(quantized).clamp(-128.0, 127.0).to(torch.int8)
        return [dx_quant.detach().cpu().numpy(), dgamma.detach().cpu().numpy()]

    from en_dtypes import hifloat8

    dx_clamped = quantized.clamp(-32768.0, 32768.0).detach().cpu().numpy()
    return [dx_clamped.astype(hifloat8), dgamma.detach().cpu().numpy()]


class RmsNormGradQuantTorchReference:
    """Device-native FP32 PyTorch third_party reference for RmsNormGradQuant kernel/GEIR."""

    def __call__(
        self,
        dy,
        x,
        rstd,
        gamma,
        scales_x,
        offset_x=None,
        quant_mode="static",
        div_mode=True,
        dst_type=None,
        output_dtypes=None,
        input_formats=None,
        **kwargs,
    ):
        del input_formats
        dst_code = _resolve_dst_type(
            dst_type=dst_type, output_dtypes=output_dtypes, kwargs=kwargs
        )
        return _torch_device_reference(
            dy,
            x,
            rstd,
            gamma,
            scales_x,
            offset_x=offset_x,
            quant_mode=quant_mode,
            div_mode=div_mode,
            dst_type=dst_code,
        )


class AclnnRmsNormGradQuantTorchReference:
    """Device-native FP32 PyTorch third_party reference for aclnnRmsNormGradQuant."""

    def __call__(
        self,
        dy,
        x,
        rstd,
        gamma,
        scalesX=None,
        offsetXOptional=None,
        quantMode=None,
        divMode=None,
        output_dtypes=None,
        input_formats=None,
        **kwargs,
    ):
        del input_formats
        scales_val = scalesX if scalesX is not None else kwargs.get("scales_x")
        if scales_val is None:
            raise ValueError("scalesX/scales_x is required")
        offset_val = (
            offsetXOptional
            if offsetXOptional is not None
            else kwargs.get("offset_x_optional", kwargs.get("offset_x"))
        )
        qmode = (
            quantMode if quantMode is not None else kwargs.get("quant_mode", "static")
        )
        dmode = divMode if divMode is not None else kwargs.get("div_mode", True)
        dst_code = _resolve_dst_type(
            dst_type=kwargs.get("dst_type"),
            output_dtypes=output_dtypes,
            kwargs=kwargs,
        )
        return _torch_device_reference(
            dy,
            x,
            rstd,
            gamma,
            scales_val,
            offset_x=offset_val,
            quant_mode=qmode,
            div_mode=dmode,
            dst_type=dst_code,
        )


def rms_norm_grad_quant_golden(
    dy,
    x,
    rstd,
    gamma,
    scales_x,
    offset_x=None,
    *,
    quant_mode="static",
    div_mode=True,
    dst_type=None,
    **kwargs,
):
    """Compute [quantized dx, dgamma] from the supplied forward rstd.

    Reference basis: documented RMSNorm derivatives, with independent float64
    reductions. All trailing gamma axes are normalized, not just the last axis.
    rstd is consumed as an input; epsilon belongs only to forward input creation.
    """
    if quant_mode != "static":
        raise ValueError("RmsNormGradQuant only supports static quantization")
    dst_type = _resolve_dst_type(
        dst_type=dst_type, output_dtypes=kwargs.get("output_dtypes"), kwargs=kwargs
    )
    x_shape, gamma_shape = tuple(x.shape), tuple(gamma.shape)
    rows, cols = int(np.prod(rstd.shape)), int(np.prod(gamma_shape))
    if rows == 0 or cols == 0:
        # The gradient reduction over an empty batch is an empty sum: zero.
        return [
            _quantize(np.empty(x_shape, dtype=np.float64), dst_type),
            np.zeros(gamma_shape, dtype=np.float64),
        ]

    x_value = _as_float64(x).reshape(rows, cols)
    dy_value = _as_float64(dy).reshape(rows, cols)
    gamma_value = _as_float64(gamma).reshape(1, cols)
    rstd_value = _as_float64(rstd).reshape(rows, 1)
    normalized_x = x_value * rstd_value
    weighted_dy = dy_value * gamma_value
    dx = (
        weighted_dy
        - normalized_x
        * np.mean(
            weighted_dy * normalized_x,
            axis=1,
            keepdims=True,
        )
    ) * rstd_value
    dgamma = np.sum(dy_value * normalized_x, axis=0).reshape(gamma_shape)

    scale = _as_float64(scales_x).reshape(())
    if div_mode and scale == 0:
        raise ValueError("scales_x must be nonzero when div_mode is True")
    quantized = dx / scale if div_mode else dx * scale
    if offset_x is not None:
        quantized = quantized + _as_float64(offset_x).reshape(())
    return [_quantize(quantized.reshape(x_shape), dst_type), dgamma]


def rms_norm_grad_quant_inputs(dy, x, rstd, gamma, scales_x, offset_x=None, **kwargs):
    """Generate saved forward statistics, keeping all other valid input values.

    Random rstd values do not describe an RMSNorm forward pass. Use epsilon=1e-5
    only to construct these test inputs, and preserve rstd's declared dtype and
    shape. Empty tensors do not require a reduction.
    """
    cols = int(np.prod(gamma.shape))
    rows = int(np.prod(rstd.shape))
    if cols and rows:
        x_value = _as_float64(x).reshape(rows, cols)
        saved_rstd = (1.0 / np.sqrt(np.mean(x_value * x_value, axis=1) + 1e-5)).reshape(
            rstd.shape
        )
        if hasattr(rstd, "copy_"):
            import torch

            if isinstance(rstd, torch.Tensor):
                rstd.copy_(torch.from_numpy(saved_rstd).to(dtype=rstd.dtype))
            else:
                rstd[...] = saved_rstd
        else:
            rstd[...] = saved_rstd
    # Repair only a randomly generated zero scale; do not change valid scales.
    scales_x[scales_x == 0] = 1
    return dy, x, rstd, gamma, scales_x, offset_x


class RmsNormGradQuantTestSpec:
    golden = staticmethod(rms_norm_grad_quant_golden)
    third_party = {"torch": RmsNormGradQuantTorchReference}
    customize_inputs = staticmethod(rms_norm_grad_quant_inputs)
    # Quantized integers allow one LSB from floating-point reduction order.
    # FP32 uses mixed tolerance. HIFLOAT8 retains the framework's default
    # numerical-neighbor comparison (requant), without overriding its limits.
    tolerance = {
        "int8": {"standard": "quant"},
        # e2e (torch_npu._npu_rms_norm_backward_quant) 的 hifloat8(dst_type=290) 输出
        # tensor 的 torch dtype 是 Byte(uint8)，TTK 按 uint8 走 binary_equal，1 ULP
        # 舍入边界会误报。hifloat8 本质是浮点，按 uint8 量化语义绝对误差 <= 1（= 1
        # ULP 位差）比对，与 kernel/aclnn 的 requant 路由一致。
        "uint8": {"standard": "quant", "ptol": 0.001},
        "float32": {"standard": "mix_tolerance"},
    }


def aclnn_rms_norm_grad_quant_golden(
    dy,
    x,
    rstd,
    gamma,
    scales_x,
    offset_x_optional=None,
    quant_mode="static",
    div_mode=True,
    dx_out=None,
    dgamma_out=None,
    **kwargs,
):
    """Follow the complete ACLNN positional signature, including output slots."""
    declared = kwargs.get("original_tensor_dtypes", kwargs.get("tensor_dtypes"))
    dtype = str(declared[6]) if declared else str(getattr(dx_out, "dtype", "int8"))
    dtype = dtype.removeprefix("torch.")
    if dtype not in ("int8", "hifloat8"):
        raise ValueError(f"Unsupported ACLNN dx dtype: {dtype}")
    results = rms_norm_grad_quant_golden(
        dy,
        x,
        rstd,
        gamma,
        scales_x,
        offset_x_optional,
        quant_mode=quant_mode,
        div_mode=div_mode,
        dst_type=2 if dtype == "int8" else 34,
    )
    # Torch has no native HIFLOAT8 carrier. Keep both results as NumPy in that
    # path; ordinary ACLNN Torch inputs receive Torch results.
    if hasattr(x, "detach") and dtype == "int8":
        import torch

        if isinstance(x, torch.Tensor):
            return [torch.from_numpy(result) for result in results]
    return results


def aclnn_rms_norm_grad_quant_inputs(
    dy,
    x,
    rstd,
    gamma,
    scales_x,
    offset_x_optional=None,
    quant_mode="static",
    div_mode=True,
    dx_out=None,
    dgamma_out=None,
    **kwargs,
):
    """Return only input tensors; output placeholders and attributes are omitted."""
    return rms_norm_grad_quant_inputs(dy, x, rstd, gamma, scales_x, offset_x_optional)


class AclnnRmsNormGradQuantTestSpec:
    golden = staticmethod(aclnn_rms_norm_grad_quant_golden)
    third_party = {"torch": AclnnRmsNormGradQuantTorchReference}
    customize_inputs = staticmethod(aclnn_rms_norm_grad_quant_inputs)
    tolerance = RmsNormGradQuantTestSpec.tolerance


def _e2e_kernel_dst_type(dst_type):
    """e2e torch 枚举 dst_type（1=int8）→ 内核 dst_type（2=int8, 34=hifloat8）。"""
    if dst_type is None or int(dst_type) == 1:
        return 2
    return 34


def _npu_rms_norm_backward_quant_golden(
    dy,
    x,
    rstd,
    gamma,
    scale_x,
    offset_x=None,
    div_mode=True,
    quant_mode="static",
    dst_type=1,
    **kwargs,
):
    """torch_npu._npu_rms_norm_backward_quant 的 CPU 真值（torch 入）。

    对齐 schema _npu_rms_norm_backward_quant(dy, x, rstd, gamma, scale_x, *,
    offset_x=None, div_mode=True, quant_mode="static", dst_type=1) -> (dx, dgamma)。
    与内核 RmsNormGradQuant 语义一致，返回 [dx_quant, dgamma]。
    """
    result = _torch_device_reference(
        dy,
        x,
        rstd,
        gamma,
        scale_x,
        offset_x=offset_x,
        quant_mode=quant_mode,
        div_mode=div_mode,
        dst_type=_e2e_kernel_dst_type(dst_type),
    )
    if int(dst_type if dst_type is not None else 1) != 1:
        # hifloat8：torch_npu 用 uint8(Byte) 承载其 8-bit 存储，golden 对齐算子输出 dtype
        result[0] = result[0].view(np.uint8)
    return result


class NpuRmsNormBackwardQuantReference:
    """torch_npu._npu_rms_norm_backward_quant 三方标杆：caller device 上原生 FP32 计算。"""

    def __call__(
        self,
        dy,
        x,
        rstd,
        gamma,
        scale_x,
        offset_x=None,
        div_mode=True,
        quant_mode="static",
        dst_type=1,
        **kwargs,
    ):
        result = _torch_device_reference(
            dy,
            x,
            rstd,
            gamma,
            scale_x,
            offset_x=offset_x,
            quant_mode=quant_mode,
            div_mode=div_mode,
            dst_type=_e2e_kernel_dst_type(dst_type),
        )
        if int(dst_type if dst_type is not None else 1) != 1:
            # hifloat8：torch_npu 用 uint8(Byte) 承载其 8-bit 存储，golden 对齐算子输出 dtype
            result[0] = result[0].view(np.uint8)
        return result


def npu_rms_norm_backward_quant_inputs(
    dy,
    x,
    rstd,
    gamma,
    scale_x,
    offset_x=None,
    div_mode=True,
    quant_mode="static",
    dst_type=1,
    **kwargs,
):
    """torch_npu._npu_rms_norm_backward_quant 的输入生成：复用 kernel 修复逻辑。

    与 kernel/aclnn 一致：随机 rstd 不代表一次真实 RMSNorm 前向，需由 x 重建；
    scale_x 在 div_mode=True 时不得为 0（否则 golden 抛错），修复为 1。
    """
    return rms_norm_grad_quant_inputs(dy, x, rstd, gamma, scale_x, offset_x)


class NpuRmsNormBackwardQuantSpec:
    golden = staticmethod(_npu_rms_norm_backward_quant_golden)
    third_party = {"torch": NpuRmsNormBackwardQuantReference}
    customize_inputs = staticmethod(npu_rms_norm_backward_quant_inputs)
    tolerance = RmsNormGradQuantTestSpec.tolerance
