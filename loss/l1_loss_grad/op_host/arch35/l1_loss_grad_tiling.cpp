/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file l1_loss_grad_tiling.cpp
 * \brief l1_loss_grad tiling source file
 */
#include <graph/utils/type_utils.h>
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/l1_loss_grad_dag.h"
#include "l1_loss_grad_tiling_base.h"
#include "l1_loss_grad_tiling.h"
#include "op_host/tiling_templates_registry.h"

#include "log/log.h"
#include "op_common/op_host/infershape_broadcast_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

#include <cstdint>

namespace {
const size_t INDEX_PREDICT = 0;
} // namespace

namespace optiling {
using namespace L1LossGradKernel;
using namespace Ops::Base;

constexpr static uint64_t COMMON_TILING_PRIORITY = 0;
static const size_t INPUT_PREDICT_INDEX = 1;
static const size_t INPUT_GRADS_INDEX = 0;
static const size_t INPUT_LABEL_INDEX = 2;
static const size_t OUTPUT_Y_INDEX = 0;
static const size_t REDUCTION_INDEX = 0;

ge::graphStatus L1LossGradTiling::GetShapeAttrsInfo()
{
    auto inputGradsDesc = context_->GetInputDesc(INPUT_GRADS_INDEX);
    OP_CHECK_IF(inputGradsDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "grads"),
                return ge::GRAPH_FAILED);
    auto inputPredictDesc = context_->GetInputDesc(INPUT_PREDICT_INDEX);
    OP_CHECK_IF(inputPredictDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "predict"),
                return ge::GRAPH_FAILED);
    auto inputLabelDesc = context_->GetInputDesc(INPUT_LABEL_INDEX);
    OP_CHECK_IF(inputLabelDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "label"),
                return ge::GRAPH_FAILED);
    auto outputDesc = context_->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_CHECK_IF(outputDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "y"),
                return ge::GRAPH_FAILED);

    ge::DataType inputGradsDtype = inputGradsDesc->GetDataType();
    ge::DataType inputPredictDtype = inputPredictDesc->GetDataType();
    ge::DataType inputLabelDtype = inputLabelDesc->GetDataType();
    ge::DataType outputDtype = outputDesc->GetDataType();

    if (inputGradsDtype != inputPredictDtype) {
        std::string dtypeMsg = ToString(inputGradsDtype) + " and " + ToString(inputPredictDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grads and predict", dtypeMsg.c_str(),
                                               "The dtypes of input grads and input predict must be the same");
        return ge::GRAPH_FAILED;
    }

    if (inputGradsDtype != inputLabelDtype) {
        std::string dtypeMsg = ToString(inputGradsDtype) + " and " + ToString(inputLabelDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grads and label", dtypeMsg.c_str(),
                                               "The dtypes of input grads and input label must be the same");
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(
        inputPredictDtype != ge::DT_FLOAT16 && inputPredictDtype != ge::DT_BF16 && inputPredictDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "predict", ToString(inputPredictDtype).c_str(),
                                  "FLOAT, FLOAT16 or BF16"),
        return ge::GRAPH_FAILED);

    if (outputDtype != inputGradsDtype) {
        std::string dtypeMsg = ToString(outputDtype) + " and " + ToString(inputGradsDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "y and grads", dtypeMsg.c_str(),
                                               "The dtypes of output y and input grads must be the same");
        return ge::GRAPH_FAILED;
    }

    this->outputDtype_ = outputDtype;
    return ge::GRAPH_SUCCESS;
}

bool L1LossGradTiling::IsCapable() { return true; }

inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

ge::graphStatus L1LossGradTiling::CaluateReduceElts()
{
    float reduceEltsTemp = 1.0;

    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "attrs"),
                return ge::GRAPH_FAILED);

    const char* reductionAttr = attrs->GetAttrPointer<char>(REDUCTION_INDEX);
    const char* reduction = reductionAttr != nullptr ? reductionAttr : "mean";

    OP_CHECK_IF(strcmp(reduction, "mean") != 0 && strcmp(reduction, "sum") != 0 && strcmp(reduction, "none") != 0,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "reduction", reduction, "none, mean or sum"),
                return ge::GRAPH_FAILED);

    if (strcmp(reduction, "mean") == 0) {
        auto gradsStorageShape = context_->GetInputShape(INPUT_GRADS_INDEX);
        OP_CHECK_IF(gradsStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "grads"),
                    return ge::GRAPH_FAILED);
        auto predictStorageShape = context_->GetInputShape(INPUT_PREDICT_INDEX);
        OP_CHECK_IF(predictStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "predict"),
                    return ge::GRAPH_FAILED);
        auto labelStorageShape = context_->GetInputShape(INPUT_LABEL_INDEX);
        OP_CHECK_IF(labelStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "label"),
                    return ge::GRAPH_FAILED);
        const gert::Shape& inputGradsShape = EnsureNotScalar(gradsStorageShape->GetStorageShape());
        const gert::Shape& inputPredictShape = EnsureNotScalar(predictStorageShape->GetStorageShape());
        const gert::Shape& inputLabelShape = EnsureNotScalar(labelStorageShape->GetStorageShape());

        const std::vector<const gert::Shape*> broadcastShapes = {&inputGradsShape, &inputPredictShape,
                                                                 &inputLabelShape};
        gert::Shape broadcastOutShape;
        OP_CHECK_IF(!BroadcastShape(broadcastShapes, &broadcastOutShape),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "grads, predict and label",
                                                           ToString(broadcastShapes).c_str(),
                                                           "shapes of grads, predict and label must be broadcastable"),
                    return ge::GRAPH_FAILED);

        int64_t broadcastElts = 1;
        const size_t dimLen = broadcastOutShape.GetDimNum();
        for (size_t i = 0; i < dimLen; i++) {
            const int64_t dim = broadcastOutShape.GetDim(i);
            if (dim == 0) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "grads, predict and label",
                                                      ToString(broadcastOutShape).c_str(),
                                                      "Inputs cannot be empty tensors");
                return ge::GRAPH_FAILED;
            }
            // 广播元素数 int64 连乘上溢守卫：溢出会使 mean 除数回绕为错误值
            if (broadcastElts > INT64_MAX / dim) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "grads, predict and label", ToString(broadcastOutShape).c_str(),
                    "broadcast element count exceeds int64 range, the accumulated element count is " +
                        std::to_string(broadcastElts) + " and the dim to multiply is " + std::to_string(dim) +
                        ", the max is " + std::to_string(INT64_MAX));
                return ge::GRAPH_FAILED;
            }
            broadcastElts = broadcastElts * dim;
        }
        reduceEltsTemp = static_cast<float>(1.0 / broadcastElts);
        this->reduceElts_ = reduceEltsTemp;
    }
    OP_LOGD(context_->GetNodeName(), "[TilingData] : reduceElts=%f", reduceEltsTemp);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::CheckGradsIsScalar()
{
    auto gradsStorageShape = context_->GetInputShape(INPUT_GRADS_INDEX);
    OP_CHECK_IF(gradsStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "grads"),
                return ge::GRAPH_FAILED);
    const gert::Shape& inputGradsShape = EnsureNotScalar(gradsStorageShape->GetStorageShape());
    if (inputGradsShape.GetDimNum() == 1 && inputGradsShape.GetDim(0) == 1) {
        this->inputGradsIsScalar_ = static_cast<uint32_t>(ATTR_IS_TRUE);
        OP_LOGD(context_->GetNodeName(), "input grads is scalar");
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGD(context_->GetNodeName(), "input grads is tensor");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::DoTiling()
{
    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (this->inputGradsIsScalar_ == static_cast<uint32_t>(ATTR_IS_TRUE)) {
        if (this->outputDtype_ == ge::DT_FLOAT16) {
            BroadcastBaseTiling<L1LossGradScalarCast<half>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else if (this->outputDtype_ == ge::DT_BF16) {
            BroadcastBaseTiling<L1LossGradScalarCast<bfloat16_t>::OpDag> brcBaseTiling(
                context_, // bfloat16类型host没定义
                static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else {
            BroadcastBaseTiling<L1LossGradScalarCast<float>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        }
    } else {
        if (this->outputDtype_ == ge::DT_FLOAT16) {
            BroadcastBaseTiling<L1LossGradCast<half>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else if (this->outputDtype_ == ge::DT_BF16) {
            BroadcastBaseTiling<L1LossGradCast<bfloat16_t>::OpDag> brcBaseTiling(
                context_, // bfloat16类型host没定义
                static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else {
            BroadcastBaseTiling<L1LossGradCast<float>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        }
    }
    return baseTilingResult;
}

ge::graphStatus L1LossGradTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "L1LossGradTiling RunTiling enter.");
    // 下层已正式首报，本层仅补日志并透传
    OP_CHECK_IF(CheckGradsIsScalar() == ge::GRAPH_FAILED,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "check inputGrads is scalar failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CaluateReduceElts() == ge::GRAPH_FAILED,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "get CalculateReduceElts failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(DoTiling() == ge::GRAPH_FAILED, OP_LOGE_WITHOUT_REPORT(context_, "DoTiling failed"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t L1LossGradTiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus L1LossGradTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus L1LossGradTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus L1LossGradTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus TilingPrepareForL1LossGrad(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

// EZ1008 正式上报：合法输入下 Tiling 执行失败（Arglist: opName, reason）
static ge::graphStatus ReportTilingFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

static ge::graphStatus Tiling4L1LossGrad(gert::TilingContext* tilingContextGen)
{
    if (tilingContextGen == nullptr) {
        return ReportTilingFailure("L1LossGrad", "tiling context is nullptr");
    }
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4L1LossGrad rt2.0 is running.");
    auto compileInfo = static_cast<const L1LossGradCompileInfo*>(tilingContextGen->GetCompileInfo());
    OP_CHECK_IF(compileInfo == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    (tilingContextGen->GetNodeName() != nullptr ? tilingContextGen->GetNodeName() : "L1LossGrad"),
                    "compile info"),
                return ge::GRAPH_FAILED);
    OP_LOGD(tilingContextGen, "Enter ascendc L1LossGradTiling");
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tilingContextGen);
}
// register tiling interface of the L1LossGrad.
IMPL_OP_OPTILING(L1LossGrad).Tiling(Tiling4L1LossGrad).TilingParse<L1LossGradCompileInfo>(TilingPrepareForL1LossGrad);

REGISTER_OPS_TILING_TEMPLATE(L1LossGrad, L1LossGradTiling, COMMON_TILING_PRIORITY);
} // namespace optiling
