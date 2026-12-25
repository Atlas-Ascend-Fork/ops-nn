# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Self-contained CPU and CUDA FP32 references for AddRmsNormQuantV2 (+ shared E2E) on Ascend 950.

- Primary golden (CPU NumPy): retains FP32 intermediates in normal mode and promotes
  to FP64 intermediates when TTK promotes inputs to float64 (golden_mode=Promote under
  --compare cross_check / mix_tolerance).
- Third-party reference (GPU PyTorch): executes natively on x1.device (CUDA FP32 on
  A100 XPU servers) with zero CPU round-trips during computation, converting only the
  non-PyTorch hifloat8 storage dtype at final encoding.
- V2 master contracts covered: optional rmsNormOut / resOut, optional xOut (PR !18452:
  xOut=None returns None at slot 2 when rmsNormOut is requested), [1] scalar scale/zp1
  broadcast, INT8 zeroPoints1Optional, and historical [1, N] gamma/beta alias.
- Comparison: uses TTK 033cc5ab+ compliant Spec.tolerance (no CLI-only 'requant' key
  and no custom Spec.compare hook, so --compare cross_check works natively on float outputs).
- Usage: pass this single .py file to TTK via --plugin (do NOT pass the golden/ dir)
  and always specify --pc=1.
"""

import numpy as np
import ml_dtypes
from en_dtypes import hifloat8

__spec__ = {
    "add_rms_norm_quant_v2": "AddRmsNormQuantV2TestSpec",
    "AddRmsNormQuantV2": "AddRmsNormQuantV2TestSpec",
    "aclnnAddRmsNormQuantV2": "AclnnAddRmsNormQuantV2TestSpec",
    "torch_npu.npu_add_rms_norm_quant": "TorchAddRmsNormQuantTestSpec",
    "torch.ops.npu.npu_add_rms_norm_quant": "TorchAddRmsNormQuantTestSpec",
}

_DST_TYPES = {2: "int8", 34: "hifloat8", 35: "float8_e5m2", 36: "float8_e4m3fn"}
_TORCH_DST_TYPES = {
    1: "int8",
    23: "float8_e5m2",
    24: "float8_e4m3fn",
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
}
_NUMPY_TYPES = {
    "int8": np.int8,
    "hifloat8": hifloat8,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
}
_SATURATION = {
    "int8": (-128.0, 127.0),
    "hifloat8": (-32768.0, 32768.0),
    "float8_e5m2": (-57344.0, 57344.0),
    "float8_e4m3fn": (-448.0, 448.0),
}
# float8 uses TTK official mix_tolerance ("requant" is CLI-only in Spec validator);
# hifloat8 is omitted so TTK resolve._dtype_policy natively routes it to requant.
_TOLERANCE = {
    "int8": {"standard": "quant"},
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
}


def _dtype_name(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.removeprefix("torch.")
    try:
        return np.dtype(value).name
    except (TypeError, ValueError):
        return str(value).removeprefix("torch.")


def _numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        import torch

        t = value.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e5m2:
            return t.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2)
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.numpy()
    return np.asarray(value)


def _quant_dtype(
    dst_type=None,
    output_dtypes=None,
    output=None,
    tensor_dtypes=None,
    out_idx=8,
    original_output_dtypes=None,
    original_tensor_dtypes=None,
):
    candidates = []
    if original_output_dtypes:
        candidates.append(original_output_dtypes[0])
    if (
        original_tensor_dtypes
        and len(original_tensor_dtypes) > out_idx
        and original_tensor_dtypes[out_idx] is not None
    ):
        candidates.append(original_tensor_dtypes[out_idx])
    if output is not None:
        candidates.append(getattr(output, "dtype", None))
    if output_dtypes:
        candidates.append(output_dtypes[0])
    if (
        tensor_dtypes
        and len(tensor_dtypes) > out_idx
        and tensor_dtypes[out_idx] is not None
    ):
        candidates.append(tensor_dtypes[out_idx])
    for cand in candidates:
        name = _dtype_name(cand)
        if name in _NUMPY_TYPES:
            return name
    if dst_type is not None and int(dst_type) in _DST_TYPES:
        return _DST_TYPES[int(dst_type)]
    raise ValueError(
        f"Unsupported quantized output dtype: candidates={candidates!r}, dst_type={dst_type!r}"
    )


def _squeeze_1xn_numpy(arr):
    if arr is not None and arr.ndim == 2 and arr.shape[0] == 1:
        return arr.reshape(-1)
    return arr


def _squeeze_1xn_torch(t):
    if t is not None and t.ndim == 2 and t.shape[0] == 1:
        return t.reshape(-1)
    return t


def _resolve_v2_optional_outputs(
    x_out, rms_norm_out, output_shapes=None, output_dtypes=None
):
    """Determine (output_x, output_res) for ACLNN V2 across CPU golden and XPU routes."""
    if rms_norm_out is not None:
        output_res = True
    elif output_shapes is not None and len(output_shapes) > 3:
        output_res = output_shapes[3] is not None
    elif output_dtypes is not None and len(output_dtypes) > 3:
        output_res = (
            output_dtypes[3] is not None and str(output_dtypes[3]).lower() != "none"
        )
    else:
        output_res = False

    if x_out is not None:
        output_x = True
    elif output_shapes is not None and len(output_shapes) > 2:
        output_x = output_shapes[2] is not None
    elif (
        output_dtypes is not None
        and len(output_dtypes) > 2
        and (output_dtypes[2] is None or str(output_dtypes[2]).lower() == "none")
    ):
        output_x = False
    elif rms_norm_out is not None:
        # CPU ACLNN call supplied rmsNormOut tensor directly while passing xOut=None.
        output_x = False
    else:
        output_x = True
    return output_x, output_res


def _quantize_numpy(value, scale, zero_point, div_mode, dtype, comp):
    scale_arr = np.asarray(scale, dtype=comp)
    scaled = value / scale_arr if div_mode else value * scale_arr
    if zero_point is not None:
        scaled = scaled + np.asarray(zero_point, dtype=comp)
    low, high = _SATURATION[dtype]
    scaled = np.nan_to_num(scaled, nan=comp(0.0), neginf=comp(low), posinf=comp(high))
    if dtype == "int8":
        scaled = np.rint(scaled)
    return np.clip(scaled, comp(low), comp(high)).astype(_NUMPY_TYPES[dtype])


def _numpy_reference(
    x1,
    x2,
    gamma,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    bias,
    epsilon,
    div_mode,
    dtype,
    output_x=True,
    output_res=False,
    allow_1xn_alias=False,
):
    x1 = _numpy(x1)
    x2 = _numpy(x2)
    gamma = _numpy(gamma)
    scales1 = _numpy(scales1)
    scales2 = _numpy(scales2)
    zero_points1 = _numpy(zero_points1)
    zero_points2 = _numpy(zero_points2)
    bias = _numpy(bias)
    if allow_1xn_alias:
        gamma = _squeeze_1xn_numpy(gamma)
        bias = _squeeze_1xn_numpy(bias)

    promoted = _dtype_name(x1.dtype) == "float64"
    comp = np.float64 if promoted else np.float32
    x_out_dtype = np.float64 if promoted else x1.dtype

    x_sum = x1.astype(comp) + x2.astype(comp)
    if x_sum.size:
        if x_sum.ndim == 0:
            axes = ()
        else:
            norm_rank = min(max(gamma.ndim, 1), x_sum.ndim)
            axes = tuple(range(x_sum.ndim - norm_rank, x_sum.ndim))
        variance = np.mean(x_sum * x_sum, axis=axes, keepdims=True)
        eps = comp(np.float32(epsilon))
        normalized = x_sum / np.sqrt(variance + eps)
        normalized = (normalized * gamma.astype(comp)).reshape(x1.shape)
    else:
        normalized = x_sum.copy()

    residual = normalized.astype(x_out_dtype) if output_res else None
    value = normalized if bias is None else normalized + bias.astype(comp)
    y1 = _quantize_numpy(value, scales1, zero_points1, div_mode, dtype, comp).reshape(
        x1.shape
    )
    y2 = None
    if scales2 is not None or zero_points2 is not None:
        eff_scales2 = np.array(1.0, dtype=comp) if scales2 is None else scales2
        y2 = _quantize_numpy(
            value, eff_scales2, zero_points2, div_mode, dtype, comp
        ).reshape(x1.shape)
    x_res = x_sum.astype(x_out_dtype) if output_x else None
    return [y1, y2, x_res, residual]


def _torch_dtype_for_name(name):
    import torch

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported floating dtype for torch cast: {name!r}")
    return mapping[name]


def _to_fp32_tensor(value, device):
    import torch

    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=torch.float32)
    arr = _numpy(value)
    return torch.as_tensor(
        np.asarray(arr, dtype=np.float32), device=device, dtype=torch.float32
    )


def _encode_quantized_torch(scaled, dtype):
    import torch

    if dtype == "int8":
        return scaled.to(torch.int8)
    if dtype == "float8_e4m3fn":
        return scaled.to(torch.float8_e4m3fn)
    if dtype == "float8_e5m2":
        return scaled.to(torch.float8_e5m2)
    if dtype == "hifloat8":
        return scaled.detach().cpu().numpy().astype(hifloat8)
    raise ValueError(f"Unsupported quantized output dtype: {dtype!r}")


def _torch_reference(
    x1,
    x2,
    gamma,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    bias,
    epsilon,
    div_mode,
    dtype,
    output_x=True,
    output_res=False,
    allow_1xn_alias=False,
):
    import torch

    device = x1.device if isinstance(x1, torch.Tensor) else torch.device("cpu")
    x_torch_dtype = (
        x1.dtype
        if isinstance(x1, torch.Tensor)
        else _torch_dtype_for_name(_dtype_name(np.asarray(x1).dtype))
    )

    x1_f = _to_fp32_tensor(x1, device)
    x2_f = _to_fp32_tensor(x2, device)
    gamma_f = _to_fp32_tensor(gamma, device)
    s1_f = _to_fp32_tensor(scales1, device)
    s2_f = _to_fp32_tensor(scales2, device)
    zp1_f = _to_fp32_tensor(zero_points1, device)
    zp2_f = _to_fp32_tensor(zero_points2, device)
    bias_f = _to_fp32_tensor(bias, device)
    if allow_1xn_alias:
        gamma_f = _squeeze_1xn_torch(gamma_f)
        bias_f = _squeeze_1xn_torch(bias_f)

    x_sum = x1_f + x2_f
    if x_sum.numel():
        if x_sum.ndim == 0:
            axes = ()
        else:
            norm_rank = min(max(gamma_f.ndim, 1), x_sum.ndim)
            axes = tuple(range(x_sum.ndim - norm_rank, x_sum.ndim))
        variance = torch.mean(torch.square(x_sum), dim=axes, keepdim=True)
        rstd = torch.rsqrt(variance + float(np.float32(epsilon)))
        normalized = (x_sum * rstd * gamma_f).reshape(x1_f.shape)
    else:
        normalized = x_sum.clone()

    residual = normalized.to(x_torch_dtype) if output_res else None
    value = normalized if bias_f is None else normalized + bias_f
    low, high = _SATURATION[dtype]

    def quant(scale_t, zp_t):
        scaled = value / scale_t if div_mode else value * scale_t
        if zp_t is not None:
            scaled = scaled + zp_t
        scaled = torch.nan_to_num(scaled, nan=0.0, neginf=low, posinf=high)
        if dtype == "int8":
            scaled = torch.round(scaled)
        scaled = scaled.clamp(low, high).reshape(x1_f.shape)
        return _encode_quantized_torch(scaled, dtype)

    y1 = quant(s1_f, zp1_f)
    y2 = None
    if s2_f is not None or zp2_f is not None:
        eff_s2 = (
            torch.ones((), device=device, dtype=torch.float32) if s2_f is None else s2_f
        )
        y2 = quant(eff_s2, zp2_f)
    x_res = x_sum.to(x_torch_dtype) if output_x else None
    return [y1, y2, x_res, residual]


def add_rms_norm_quant_v2(
    x1,
    x2,
    gamma,
    scales1,
    scales2=None,
    zero_points1=None,
    zero_points2=None,
    bias=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    dst_type=2,
    output_res=False,
    output_dtypes=None,
    **kwargs,
):
    dtype = _quant_dtype(
        dst_type=dst_type,
        output_dtypes=output_dtypes,
        original_output_dtypes=kwargs.get("original_output_dtypes"),
    )
    return _numpy_reference(
        x1,
        x2,
        gamma,
        scales1,
        scales2,
        zero_points1,
        zero_points2,
        bias,
        epsilon,
        div_mode,
        dtype,
        output_x=True,
        output_res=bool(output_res),
        allow_1xn_alias=False,
    )


def aclnn_add_rms_norm_quant_v2(
    x1,
    x2,
    gamma,
    scales1,
    scales2_optional=None,
    zero_points1_optional=None,
    zero_points2_optional=None,
    beta_optional=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    y1_out=None,
    y2_out=None,
    x_out=None,
    rms_norm_out=None,
    dst_type=None,
    output_dtypes=None,
    output_shapes=None,
    tensor_dtypes=None,
    **kwargs,
):
    s2 = (
        scales2_optional
        if scales2_optional is not None
        else kwargs.get("scales2Optional")
    )
    zp1 = (
        zero_points1_optional
        if zero_points1_optional is not None
        else kwargs.get("zeroPoints1Optional")
    )
    zp2 = (
        zero_points2_optional
        if zero_points2_optional is not None
        else kwargs.get("zeroPoints2Optional")
    )
    beta = beta_optional if beta_optional is not None else kwargs.get("betaOptional")
    dm = kwargs.get("divMode", div_mode)
    y1 = y1_out if y1_out is not None else kwargs.get("y1Out")
    xo = x_out if x_out is not None else kwargs.get("xOut")
    ro = rms_norm_out if rms_norm_out is not None else kwargs.get("rmsNormOut")
    output_x, output_res = _resolve_v2_optional_outputs(
        xo, ro, output_shapes, output_dtypes
    )
    dtype = _quant_dtype(
        dst_type=dst_type if dst_type is not None else 2,
        output_dtypes=output_dtypes,
        output=y1,
        tensor_dtypes=tensor_dtypes,
        out_idx=8,
        original_output_dtypes=kwargs.get("original_output_dtypes"),
        original_tensor_dtypes=kwargs.get("original_tensor_dtypes"),
    )
    return _numpy_reference(
        x1,
        x2,
        gamma,
        scales1,
        s2,
        zp1,
        zp2,
        beta,
        epsilon,
        dm,
        dtype,
        output_x=output_x,
        output_res=output_res,
        allow_1xn_alias=True,
    )


class TorchNativeReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        scales2=None,
        zero_points1=None,
        zero_points2=None,
        bias=None,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        dst_type=2,
        output_res=False,
        output_dtypes=None,
        **kwargs,
    ):
        dtype = _quant_dtype(
            dst_type=dst_type,
            output_dtypes=output_dtypes,
            original_output_dtypes=kwargs.get("original_output_dtypes"),
        )
        return _torch_reference(
            x1,
            x2,
            gamma,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            bias,
            epsilon,
            div_mode,
            dtype,
            output_x=True,
            output_res=bool(output_res),
            allow_1xn_alias=False,
        )


class TorchAclnnReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        scales2Optional=None,
        zeroPoints1Optional=None,
        zeroPoints2Optional=None,
        betaOptional=None,
        axis=-1,
        epsilon=1e-6,
        divMode=True,
        y1Out=None,
        y2Out=None,
        xOut=None,
        rmsNormOut=None,
        dst_type=None,
        output_dtypes=None,
        output_shapes=None,
        tensor_dtypes=None,
        **kwargs,
    ):
        s2 = (
            scales2Optional
            if scales2Optional is not None
            else kwargs.get("scales2_optional")
        )
        zp1 = (
            zeroPoints1Optional
            if zeroPoints1Optional is not None
            else kwargs.get("zero_points1_optional")
        )
        zp2 = (
            zeroPoints2Optional
            if zeroPoints2Optional is not None
            else kwargs.get("zero_points2_optional")
        )
        beta = betaOptional if betaOptional is not None else kwargs.get("beta_optional")
        dm = kwargs.get("div_mode", divMode)
        y1 = y1Out if y1Out is not None else kwargs.get("y1_out")
        xo = xOut if xOut is not None else kwargs.get("x_out")
        ro = rmsNormOut if rmsNormOut is not None else kwargs.get("rms_norm_out")
        if (
            y1 is None
            and dst_type is None
            and output_dtypes is None
            and tensor_dtypes is None
        ):
            raise ValueError(
                "ACLNN third_party requires output dtype metadata (output_dtypes, tensor_dtypes, y1Out, or dst_type)"
            )
        output_x, output_res = _resolve_v2_optional_outputs(
            xo, ro, output_shapes, output_dtypes
        )
        dtype = _quant_dtype(
            dst_type=dst_type,
            output_dtypes=output_dtypes,
            output=y1,
            tensor_dtypes=tensor_dtypes,
            out_idx=8,
            original_output_dtypes=kwargs.get("original_output_dtypes"),
            original_tensor_dtypes=kwargs.get("original_tensor_dtypes"),
        )
        return _torch_reference(
            x1,
            x2,
            gamma,
            scales1,
            s2,
            zp1,
            zp2,
            beta,
            epsilon,
            dm,
            dtype,
            output_x=output_x,
            output_res=output_res,
            allow_1xn_alias=True,
        )


def torch_add_rms_norm_quant(
    x1,
    x2,
    gamma,
    scales1,
    zero_points1=None,
    beta=None,
    scales2=None,
    zero_points2=None,
    *,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    dst_type=None,
    **kwargs,
):
    """Actual torch_npu schema; on 950 beta selects V2, otherwise V1."""
    if axis != -1:
        raise ValueError("torch_npu.npu_add_rms_norm_quant requires axis=-1")
    dtype = _TORCH_DST_TYPES[1 if dst_type is None else dst_type]
    return _numpy_reference(
        x1,
        x2,
        gamma,
        scales1,
        scales2,
        zero_points1,
        zero_points2,
        beta,
        epsilon,
        div_mode,
        dtype,
        output_x=True,
        output_res=False,
        allow_1xn_alias=True,
    )[:3]


class TorchE2eReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        zero_points1=None,
        beta=None,
        scales2=None,
        zero_points2=None,
        *,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        dst_type=None,
        **kwargs,
    ):
        dtype = _TORCH_DST_TYPES[1 if dst_type is None else dst_type]
        return _torch_reference(
            x1,
            x2,
            gamma,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            beta,
            epsilon,
            div_mode,
            dtype,
            output_x=True,
            output_res=False,
            allow_1xn_alias=True,
        )[:3]


class AddRmsNormQuantV2TestSpec:
    golden = staticmethod(add_rms_norm_quant_v2)
    third_party = {"torch": TorchNativeReference}
    tolerance = _TOLERANCE


class AclnnAddRmsNormQuantV2TestSpec:
    golden = staticmethod(aclnn_add_rms_norm_quant_v2)
    third_party = {"torch": TorchAclnnReference}
    tolerance = _TOLERANCE


class TorchAddRmsNormQuantTestSpec:
    golden = staticmethod(torch_add_rms_norm_quant)
    third_party = {"torch": TorchE2eReference}
    tolerance = _TOLERANCE

    @staticmethod
    def pre_compare(y1, y2, x_out, golden_y1, golden_y2, golden_x_out):
        # torch_npu stores HIFLOAT8 in uint8 tensors. Preserve the encoded bits
        # while restoring the semantic dtype used by the standard comparator.
        outputs = [y1, y2, x_out]
        goldens = [golden_y1, golden_y2, golden_x_out]
        for index in (0, 1):
            if (
                goldens[index] is not None
                and goldens[index].dtype.name == "hifloat8"
                and outputs[index].dtype in (np.dtype("uint8"), np.dtype("int8"))
            ):
                outputs[index] = outputs[index].view(hifloat8)
        return outputs + goldens
