#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import ctypes

import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, AclTensor

FAST_BN_RESULT_CNT = 3
FAST_BN_TENSOR_INPUT_CNT = 7
# gradInput与gradOut同数据格式。ATK给输出取format时不带name，首轮下标为输出序号，
# 其后各轮下标为入参总个数（7个Tensor、training、eps、outputMask、version）加输出序号
FAST_BN_GRAD_INPUT_INDEX = (0, 11)


def GetDataFormat(dims):
    if dims == 2:
        return AclFormat.ACL_FORMAT_NC
    if dims == 3:
        return AclFormat.ACL_FORMAT_NCL
    if dims == 4:
        return AclFormat.ACL_FORMAT_NCHW
    if dims == 5:
        return AclFormat.ACL_FORMAT_NCDHW
    return AclFormat.ACL_FORMAT_ND


@register("function_aclnnFastBatchNormBackward")
class aclnnFastBatchNormBackwardExecutor(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        gradOut = input_data.kwargs["gradOut"]
        input_x = input_data.kwargs["input"]
        weight = input_data.kwargs["weight"]
        runningMean = input_data.kwargs["runningMean"]
        runningVar = input_data.kwargs["runningVar"]
        saveMean = input_data.kwargs["saveMean"]
        saveInvstd = input_data.kwargs["saveInvstd"]
        training = input_data.kwargs["training"]
        eps = input_data.kwargs["eps"]
        outputMask = input_data.kwargs["outputmask"]

        # 可选入参传空指针时，接口内部按默认值处理：weight、runningVar、saveInvstd取1，其余取0
        dimC = input_x.shape[1]
        if weight is None:
            weight = torch.ones(dimC)
        if runningMean is None:
            runningMean = torch.zeros(dimC)
        if runningVar is None:
            runningVar = torch.ones(dimC)
        if saveMean is None:
            saveMean = torch.zeros(dimC)
        if saveInvstd is None:
            saveInvstd = torch.ones(dimC)

        gradOutF = gradOut.to(torch.float64)
        inputF = input_x.to(torch.float64)
        weightF = weight.to(torch.float64)
        dims = gradOutF.dim()
        reduceDims = [d for d in range(dims) if d != 1]
        channelShape = [1] * dims
        channelShape[1] = dimC
        sumDy = torch.sum(gradOutF, dim=reduceDims)
        gradBias = sumDy
        # 训练态使用saveMean、saveInvstd，推理态使用runningMean、runningVar，rstd = 1 / sqrt(var + eps)
        if training:
            meanF = saveMean.to(torch.float64)
            rstd = torch.rsqrt(saveInvstd.to(torch.float64) + eps)
        else:
            meanF = runningMean.to(torch.float64)
            rstd = torch.rsqrt(runningVar.to(torch.float64) + eps)
        xSubMean = inputF - meanF.reshape(channelShape)
        sumDyXmu = torch.sum(gradOutF * xSubMean, dim=reduceDims)
        gradWeight = sumDyXmu * rstd
        if training:
            reduceNum = gradOutF.numel() // dimC if dimC > 0 else 0
            if reduceNum > 0:
                meanDy = sumDy / reduceNum
                meanDyXmu = sumDyXmu / reduceNum
            else:
                meanDy = torch.zeros_like(sumDy)
                meanDyXmu = torch.zeros_like(sumDyXmu)
            scaleDyXmu = (rstd * rstd * meanDyXmu).reshape(channelShape)
            gradInput = gradOutF - meanDy.reshape(channelShape) - xSubMean * scaleDyXmu
        else:
            gradInput = gradOutF
        gradInput = gradInput * (rstd * weightF).reshape(channelShape)

        outDtype = gradOut.dtype
        shapeList = [gradOut.shape, (dimC,), (dimC,)]
        resList = []
        for i in range(FAST_BN_RESULT_CNT):
            if outputMask[i]:
                resList.append([gradInput, gradWeight, gradBias][i].to(outDtype))
            else:
                resList.append(torch.zeros(shapeList[i], dtype=outDtype))

        return tuple(resList)


class aclnnFastBatchNormBackwardAclnnApi(AclnnBaseApi):
    useDataFormat = True

    def __init__(self, task_result, backend):
        super().__init__(task_result, backend)
        self.outputMask = []
        self.shapeList = []
        self.dtypeList = []
        self.dims = 0

    def get_format(self, input_data: InputDataset, index=None, name=None):
        if name == "gradOut" or name == "input":
            gradOut = input_data.kwargs["gradOut"]
            self.outputMask = input_data.kwargs["outputmask"]
            dimC = gradOut.shape[1]
            self.dims = gradOut.dim()
            self.shapeList = [gradOut.shape, (dimC,), (dimC,)]
            self.dtypeList = [gradOut.dtype, gradOut.dtype, gradOut.dtype]
            return self.SelectFormat()
        if index in FAST_BN_GRAD_INPUT_INDEX:
            return self.SelectFormat()
        return AclFormat.ACL_FORMAT_ND

    def SelectFormat(self):
        if self.useDataFormat:
            return GetDataFormat(self.dims)
        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        inputArgs, outputPackages = super().init_by_input_data(input_data)
        # 可选入参为空指针时，ATK给出的是c_void_p，需转成aclTensor指针类型的空指针才能传入接口
        aclTensorPtr = ctypes.POINTER(AclTensor)
        for i in range(FAST_BN_TENSOR_INPUT_CNT):
            if isinstance(inputArgs[i], ctypes.c_void_p):
                inputArgs[i] = ctypes.cast(inputArgs[i], aclTensorPtr)
        return inputArgs, outputPackages

    def after_call(self, output_packages):
        output = []
        for i in range(FAST_BN_RESULT_CNT):
            if self.outputMask[i]:
                output.append(self.acl_tensor_to_torch(output_packages[i]))
            else:
                output.append(torch.zeros(self.shapeList[i], dtype=self.dtypeList[i]))
        return output


@register("aclnnFastBatchNormBackward_aclnn_api")
class aclnnFastBatchNormBackwardAclnnDataFormatApi(aclnnFastBatchNormBackwardAclnnApi):
    useDataFormat = True


@register("aclnnFastBatchNormBackward_aclnn_api_nd")
class aclnnFastBatchNormBackwardAclnnNdFormatApi(aclnnFastBatchNormBackwardAclnnApi):
    useDataFormat = False
