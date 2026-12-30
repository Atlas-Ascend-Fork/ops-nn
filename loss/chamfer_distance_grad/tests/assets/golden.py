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

"""ChamferDistanceGrad Kernel/GEIR和ACLNN TestSpec。"""

__spec__ = {
    "chamfer_distance_grad": "ChamferDistanceGradKernelSpec",
    "aclnnChamferDistanceBackward": "AclnnChamferDistanceBackwardSpec",
}

import torch


def _squeeze_last_dim(tensor):
    if tensor.ndim == 3 and tensor.shape[-1] == 1:
        return tensor.squeeze(-1)
    return tensor


def _torch_chamfer_distance_grad(
    xyz1,
    xyz2,
    idx1,
    idx2,
    grad_dist1,
    grad_dist2,
):
    """使用Torch小算子计算ChamferDistanceGrad。"""
    xyz1 = torch.as_tensor(xyz1)
    xyz2 = torch.as_tensor(xyz2)
    idx1 = _squeeze_last_dim(torch.as_tensor(idx1))
    idx2 = _squeeze_last_dim(torch.as_tensor(idx2))
    grad_dist1 = _squeeze_last_dim(torch.as_tensor(grad_dist1))
    grad_dist2 = _squeeze_last_dim(torch.as_tensor(grad_dist2))

    xyz1_dtype = xyz1.dtype
    xyz2_dtype = xyz2.dtype
    coord_dim = xyz1.shape[-1]

    xyz1_fp32 = xyz1.to(torch.float32)
    xyz2_fp32 = xyz2.to(torch.float32)
    idx1 = idx1.to(device=xyz1.device, dtype=torch.int64)
    idx2 = idx2.to(device=xyz2.device, dtype=torch.int64)
    grad_dist1 = grad_dist1.to(
        device=xyz1.device,
        dtype=torch.float32,
    )
    grad_dist2 = grad_dist2.to(
        device=xyz2.device,
        dtype=torch.float32,
    )

    idx1_expand = idx1.unsqueeze(-1).expand(
        *idx1.shape,
        coord_dim,
    )
    idx2_expand = idx2.unsqueeze(-1).expand(
        *idx2.shape,
        coord_dim,
    )

    matched_xyz2 = torch.gather(
        xyz2_fp32,
        dim=1,
        index=idx1_expand,
    )
    matched_xyz1 = torch.gather(
        xyz1_fp32,
        dim=1,
        index=idx2_expand,
    )

    grad_pair1 = grad_dist1.unsqueeze(-1) * (xyz1_fp32 - matched_xyz2) * 2.0
    grad_pair2 = grad_dist2.unsqueeze(-1) * (xyz2_fp32 - matched_xyz1) * 2.0

    grad_xyz2_from_dist1 = torch.zeros_like(xyz2_fp32).scatter_add(
        dim=1,
        index=idx1_expand,
        src=-grad_pair1,
    )
    grad_xyz1_from_dist2 = torch.zeros_like(xyz1_fp32).scatter_add(
        dim=1,
        index=idx2_expand,
        src=-grad_pair2,
    )

    grad_xyz1 = (grad_pair1 + grad_xyz1_from_dist2).to(xyz1_dtype)
    grad_xyz2 = (grad_pair2 + grad_xyz2_from_dist1).to(xyz2_dtype)

    return grad_xyz1, grad_xyz2


def _prepare_pytorch3d_inputs(
    xyz1,
    xyz2,
    idx1,
    idx2,
    grad_dist1,
    grad_dist2,
):
    """在性能统计前完成PyTorch3D输入预处理。"""
    idx1 = _squeeze_last_dim(idx1)
    idx2 = _squeeze_last_dim(idx2)
    grad_dist1 = _squeeze_last_dim(grad_dist1)
    grad_dist2 = _squeeze_last_dim(grad_dist2)

    xyz1_dtype = xyz1.dtype
    xyz2_dtype = xyz2.dtype

    xyz1 = xyz1.to(torch.float32).requires_grad_(True)
    xyz2 = xyz2.to(torch.float32).requires_grad_(True)
    idx1 = idx1.to(device=xyz1.device, dtype=torch.int64)
    idx2 = idx2.to(device=xyz2.device, dtype=torch.int64)
    grad_dist1 = grad_dist1.to(
        device=xyz1.device,
        dtype=torch.float32,
    )
    grad_dist2 = grad_dist2.to(
        device=xyz2.device,
        dtype=torch.float32,
    )

    batch_size = xyz1.shape[0]
    num_n = xyz1.shape[1]
    num_m = xyz2.shape[1]
    coord_dim = xyz1.shape[-1]

    return (
        xyz1,
        xyz2,
        idx1.unsqueeze(-1).expand(*idx1.shape, coord_dim),
        idx2.unsqueeze(-1).expand(*idx2.shape, coord_dim),
        grad_dist1,
        grad_dist2,
        batch_size,
        num_n,
        num_m,
        coord_dim,
        xyz1_dtype,
        xyz2_dtype,
    )


def _pytorch3d_chamfer_distance_grad(
    chamfer_distance,
    xyz1,
    xyz2,
    idx1_expand,
    idx2_expand,
    grad_dist1,
    grad_dist2,
    batch_size,
    num_n,
    num_m,
    coord_dim,
    xyz1_dtype,
    xyz2_dtype,
):
    """调用PyTorch3D竞品接口计算ChamferDistanceGrad。"""
    matched_xyz2 = torch.gather(
        xyz2,
        dim=1,
        index=idx1_expand,
    )
    matched_xyz1 = torch.gather(
        xyz1,
        dim=1,
        index=idx2_expand,
    )

    dist1, _ = chamfer_distance(
        xyz1.reshape(batch_size * num_n, 1, coord_dim),
        matched_xyz2.reshape(batch_size * num_n, 1, coord_dim),
        batch_reduction=None,
        point_reduction=None,
        norm=2,
        single_directional=True,
    )
    dist2, _ = chamfer_distance(
        xyz2.reshape(batch_size * num_m, 1, coord_dim),
        matched_xyz1.reshape(batch_size * num_m, 1, coord_dim),
        batch_reduction=None,
        point_reduction=None,
        norm=2,
        single_directional=True,
    )

    grad_xyz1, grad_xyz2 = torch.autograd.grad(
        outputs=(
            dist1.reshape(batch_size, num_n),
            dist2.reshape(batch_size, num_m),
        ),
        inputs=(xyz1, xyz2),
        grad_outputs=(grad_dist1, grad_dist2),
    )

    return (
        grad_xyz1.to(xyz1_dtype),
        grad_xyz2.to(xyz2_dtype),
    )


class ChamferDistanceGradKernelSpec:
    """ChamferDistanceGrad Kernel/GEIR TestSpec。"""

    def golden(
        xyz1,
        xyz2,
        idx1,
        idx2,
        grad_dist1,
        grad_dist2,
        **kwargs,
    ):
        grad_xyz1, grad_xyz2 = _torch_chamfer_distance_grad(
            xyz1,
            xyz2,
            idx1,
            idx2,
            grad_dist1,
            grad_dist2,
        )

        return [
            grad_xyz1.numpy(),
            grad_xyz2.numpy(),
        ]

    class ThirdPartyImpl:
        """Kernel/GEIR通路的PyTorch3D竞品实现。"""

        def __init__(
            self,
            xyz1,
            xyz2,
            idx1,
            idx2,
            grad_dist1,
            grad_dist2,
            **kwargs,
        ):
            from pytorch3d.loss import chamfer_distance

            self.chamfer_distance = chamfer_distance
            self.inputs = _prepare_pytorch3d_inputs(
                xyz1,
                xyz2,
                idx1,
                idx2,
                grad_dist1,
                grad_dist2,
            )

        def __call__(
            self,
            xyz1,
            xyz2,
            idx1,
            idx2,
            grad_dist1,
            grad_dist2,
            **kwargs,
        ):
            return list(
                _pytorch3d_chamfer_distance_grad(
                    self.chamfer_distance,
                    *self.inputs,
                )
            )

    third_party = {
        "torch": ThirdPartyImpl,
    }

    tolerance = {
        "float16": {"standard": "cross_check"},
        "float32": {"standard": "cross_check"},
    }


class AclnnChamferDistanceBackwardSpec:
    """aclnnChamferDistanceBackward ACLNN/E2E TestSpec。"""

    def golden(
        xyz1,
        xyz2,
        idx1,
        idx2,
        gradDist1,
        gradDist2,
        gradXyz1,
        gradXyz2,
        **kwargs,
    ):
        grad_xyz1, grad_xyz2 = _torch_chamfer_distance_grad(
            xyz1,
            xyz2,
            idx1,
            idx2,
            gradDist1,
            gradDist2,
        )

        return [
            grad_xyz1,
            grad_xyz2,
        ]

    class ThirdPartyImpl:
        """ACLNN/E2E通路的PyTorch3D竞品实现。"""

        def __init__(
            self,
            xyz1,
            xyz2,
            idx1,
            idx2,
            gradDist1,
            gradDist2,
            **kwargs,
        ):
            from pytorch3d.loss import chamfer_distance

            self.chamfer_distance = chamfer_distance
            self.inputs = _prepare_pytorch3d_inputs(
                xyz1,
                xyz2,
                idx1,
                idx2,
                gradDist1,
                gradDist2,
            )

        def __call__(
            self,
            xyz1,
            xyz2,
            idx1,
            idx2,
            gradDist1,
            gradDist2,
            **kwargs,
        ):
            return list(
                _pytorch3d_chamfer_distance_grad(
                    self.chamfer_distance,
                    *self.inputs,
                )
            )

    third_party = {
        "torch": ThirdPartyImpl,
    }

    tolerance = {
        "float16": {"standard": "cross_check"},
        "float32": {"standard": "cross_check"},
    }
