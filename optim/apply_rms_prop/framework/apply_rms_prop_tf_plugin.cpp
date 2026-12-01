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
 * \file apply_rms_prop_tf_plugin.cpp
 * \brief ApplyRMSProp TensorFlow plugin mapping.
 *
 * Ascend950 routes the TF node to the in-repo InplaceApplyRMSProp kernel; other SoCs
 * (and a failed SoC query) keep the built-in ApplyRMSProp mapping. The destination is
 * resolved once when this plugin library is loaded, matching the other optimizer
 * plugins (ApplyAdaMax / ApplyAdagrad / ...).
 */
#include "register/register.h"
#include "framework/plugin_util.h" /* ShouldUseInplaceOpMapping */

namespace domi {
// ApplyRMSProp / ResourceApplyRMSProp share the same input layout, so auto mapping suffices.
static bool gUseInplaceOpMapping = ShouldUseInplaceOpMapping();

static OpReceiver registerApplyOp = OpRegistrationData(gUseInplaceOpMapping ? "InplaceApplyRMSProp" : "ApplyRMSProp")
                                        .FrameworkType(TENSORFLOW)
                                        .OriginOpType(
                                            std::vector<ge::AscendString>{"ApplyRMSProp", "ResourceApplyRMSProp"})
                                        .ParseParamsByOperatorFn(AutoMappingByOpFn)
                                        .ImplyType(ImplyType::TVM);
} // namespace domi
