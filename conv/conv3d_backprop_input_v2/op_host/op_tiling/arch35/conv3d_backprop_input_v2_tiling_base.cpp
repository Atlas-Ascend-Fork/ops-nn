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
 * \file conv3d_backprop_input_v2_tiling_base.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_tiling_base.h"
#include <algorithm>
#include <cctype>
#include <string>
#include <log/log.h>
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include "op_host/tiling_templates_registry.h"
#include "error_util.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "runtime_kb_api.h"
#include "conv/common/op_host/op_tiling/convbp_tiling_debug_util.h"
#include "op_common/op_host/util/platform_util.h"

namespace {
// 与 kernel KFAST_MIN_KITER 同值: V2 精简 K 循环的 kIter 下限
constexpr uint64_t KFAST_MIN_KITER_HOST = 4;
// 启用 V2 精简 K 循环与跨块预取所需的每核 cube 计算时间下限 (us)
constexpr uint64_t CUBE_TIME_MIN_US = 10;
// fp32 未开 hf32 时 cube 按 fp32 计算, 周期数高于按 16^3 * 2 / 4 估算的值, 估算结果需乘的系数
constexpr uint64_t FP32_CUBE_CYCLE_RATIO = 8;
// 启用跨块预取所需的每核最大块数下限: 至少一个核分到两个块时才有下一块可预取
constexpr uint64_t XBLK_MIN_BLOCKS_PER_CORE = 2;
constexpr int32_t INT8_DTYPE_BYTES = 1;
constexpr uint32_t MAX_16_BIT_NUM = 65535;
constexpr uint32_t F8_C0_BITS = 5;
constexpr uint32_t F16_C0_BITS = 4;
constexpr uint32_t F32_C0_BITS = 3;
constexpr uint32_t BIT8_DATA_SIZE = 1; // for hif8 and fp8
constexpr uint64_t MAX_UINT16 = 65535;
const int32_t kInputSizeDim = 1;
const int32_t kConv3DbpDim = 5;
const int32_t strideIndex = 0;
const int32_t dilationIndex = 2;
const int32_t groupIndex = 3;
constexpr uint8_t SINGLE_CORE_DIN_SIZE = 1;
constexpr uint8_t DEFAULT_FIXED_SHIFT_VAL = 42;
constexpr uint8_t DEFAULT_FIXED_SHIFT_VAL_A16W8 = 13;
// ExtendConvTranspose/ExtendConvTransposeV2 支持的 fixed_shift_value 范围，超出范围时回退到默认值
constexpr int64_t EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MIN_FP16 = 34;
constexpr int64_t EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MAX_FP16 = 43;
constexpr int64_t EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MIN_A16W8 = 5;
constexpr int64_t EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MAX_A16W8 = 14;
constexpr uint32_t RESERVED_SIZE = 4;
constexpr uint64_t AIV_AIC_RATIO_1 = 1;
constexpr uint64_t AIV_AIC_RATIO_2 = 2;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

// ============================== 一、框架流程(TilingBaseClass 接口的公共默认实现) ==============================
ge::graphStatus Conv3DBackpropInputV2BaseTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

void Conv3DBackpropInputV2BaseTiling::Reset()
{
    hasBiasFlag_ = false;
    hasDualOutput_ = false;
    isGetTilingFromRepo = false;
    enableLocalWSplit_ = false;
    localWSplitTileW_ = 0;

    OP_TILING_CHECK(memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), 1,
                             context_->GetRawTilingData()->GetCapacity()) != EOK,
                    CUBE_INNER_ERR_REPORT(opName_, "Failed to clear tiling data"), return);
    auto& dxt = tilingData_;
    dxt.set_coreNum(1);
    dxt.set_al0Pbuffer(1);
    dxt.set_bl0Pbuffer(1);
    dxt.set_cl0Pbuffer(1);
    dxt.set_al1Pbuffer(1);
    dxt.set_bl1Pbuffer(1);
    dxt.set_iterateOrder(1);
    dxt.set_c0(1);
    dxt.set_c0BitsA(1);
    dxt.set_c0BitsB(1);
    dxt.set_enlarge(1);
    dxt.set_hf32Flag(1);
    dxt.set_initOutputFlag(1);
    dxt.set_isBiasFullLoad(1);
    dxt.set_enableVecTrans(1);
    dxt.set_enableFullLoad(0);
    dxt.set_quantMode0(0);
    dxt.set_quantMode1(0);
    dxt.set_batch(1);
    dxt.set_cin(1);
    dxt.set_cout(1);
    dxt.set_cinG(1);
    dxt.set_coutG(1);
    dxt.set_cout1(1);
    dxt.set_cout1G(1);
    dxt.set_dout(1);
    dxt.set_ho(1);
    dxt.set_wo(1);
    dxt.set_di(1);
    dxt.set_hi(1);
    dxt.set_wi(1);
    dxt.set_dk(1);
    dxt.set_hk(1);
    dxt.set_wk(1);
    dxt.set_group(1);
    dxt.set_oriGroup(1);
    dxt.set_strideD(1);
    dxt.set_strideH(1);
    dxt.set_strideW(1);
    dxt.set_padFront(1);
    dxt.set_padUp(1);
    dxt.set_padLeft(1);
    dxt.set_backpropPadUp(1);
    dxt.set_backpropPadDown(1);
    dxt.set_backpropPadLeft(1);
    dxt.set_backpropPadRight(1);
    dxt.set_dilationD(1);
    dxt.set_dilationH(1);
    dxt.set_dilationW(1);
    dxt.set_singleCoreCout(1);
    dxt.set_singleCoreCin(1);
    dxt.set_singleCoreDin(1);
    dxt.set_baseM(1);
    dxt.set_baseK(1);
    dxt.set_baseN(1);
    dxt.set_stepKa(1);
    dxt.set_stepKb(1);
    dxt.set_singleIterateDk(1);
    dxt.set_singleCoreBatch(1);
    dxt.set_singleCoreM(1);
    opName_ = nullptr;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::GetShapeAttrsInfo()
{
    if (!IsArchAfter35(context_) && !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }

    if (GetPublicShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tilingRunInfo_.m0 = BLOCK_CUBE;
    tilingRunInfo_.n0 = BLOCK_CUBE;
    tilingRunInfo_.k0 = static_cast<uint32_t>(blockSize_);
    tilingRunInfo_.mValue = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w,
                                                 static_cast<uint64_t>(tilingRunInfo_.m0));
    tilingRunInfo_.nValue = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                 static_cast<uint64_t>(tilingRunInfo_.n0));
    tilingRunInfo_.kValue = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * runInfo_.dedy_cout1_g *
                            tilingRunInfo_.k0; // kernel_d是单独的循环，不算在L0的K值上
    tilingRunInfo_.lenHkWkC0 = runInfo_.kernel_h * runInfo_.kernel_w * tilingRunInfo_.k0;
    if (GetLargeHkWkTilingMode() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    SetGroupConvMode(tilingData_);

    tilingRunInfo_.enableC04Flag = CheckC04Enable();
    if (tilingRunInfo_.enableC04Flag) {
        tilingRunInfo_.kValue = Ops::Base::CeilAlign(
            static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * C04_COUT_SIZE,
            static_cast<uint64_t>(tilingRunInfo_.k0));
        tilingRunInfo_.lenHkWkC0 = tilingRunInfo_.kValue;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

uint64_t Conv3DBackpropInputV2BaseTiling::GetTilingKey() const
{
    const uint8_t keyLoadB1 = loadB1Condition_ == ENABLE_LOCAL_W ? TPL_GM_TO_L1 : loadB1Condition_;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(loadB2Condition_, 0, keyLoadB1);
    OP_LOGD(context_->GetNodeName(), "loadB2Condition_, loadB1Condition_, kernelSplitMode_ are: [%u, %u, %u]",
            loadB2Condition_, loadB1Condition_, kernelSplitMode_);
    return tilingKey;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = GetSysWorkspaceSize();
    if (IsSocVersion960()) {
        workspaces[0] += WORKSIZE;
    }

    if (isGetTilingFromRepo) {
        workspaces[0] = usrSpaceSize;
        return ge::GRAPH_SUCCESS;
    }

    // 前置transpose暂时与 kernel拆分、splitK 互斥
    if (tilingRunInfo_.enableVecTransFlag) {
        uint64_t usrSpaceSizeForVecTrans = static_cast<uint64_t>(runInfo_.dedy_cout) * runInfo_.kernel_d *
                                           runInfo_.kernel_h * runInfo_.kernel_w *
                                           Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin),
                                                                static_cast<uint64_t>(tilingRunInfo_.n0)) *
                                           dtypeByteL0b_; // n0即Cin0
        workspaces[0] += usrSpaceSizeForVecTrans;
        OP_LOGD(opName_, "Enable vector transpose weight matrix before cube, usrSpaceSize = %ld bytes",
                usrSpaceSizeForVecTrans);
    }

    // splitK非fp32场景需要额外workspace存储fp32中间结果
    // workspace: singleCoreDin * singleCoreCin * singleCoreM * sizeof(float)
    // 每个AICore block独立slice, 故需要乘以AICore数量
    if (tilingRunInfo_.enableSplitK && tilingRunInfo_.useUbAccumForSplitK) {
        uint64_t singleCoreDin = static_cast<uint64_t>(SINGLE_CORE_DIN_SIZE);
        uint64_t singleCoreCin = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin),
                                                      static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t singleCoreM = Ops::Base::CeilAlign(
            static_cast<uint64_t>(runInfo_.dedx_h) * static_cast<uint64_t>(runInfo_.dedx_w),
            static_cast<uint64_t>(tilingRunInfo_.m0));
        uint64_t singleCoreUsrSpaceSize = singleCoreDin * singleCoreCin * singleCoreM * sizeof(float);
        uint64_t usrSpaceSizeForSplitK = tilingData_.get_coreNum() * singleCoreUsrSpaceSize;
        workspaces[0] += usrSpaceSizeForSplitK;
        OP_LOGD(opName_, "SplitK non-fp32 workspace size = %lu bytes", usrSpaceSizeForSplitK);
    }
    OP_LOGD(opName_, "workspaces[0] = %ld bytes", workspaces[0]);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::PostTiling()
{
    const size_t tilingDataSize = tilingData_.GetDataSize();
    OP_LOGD(opName_, "final tiling data size: %zu bytes", tilingDataSize);

    OP_TILING_CHECK(tilingDataSize % sizeof(uint64_t) != 0,
                    CUBE_INNER_ERR_REPORT(opName_, "tiling data size[%zu] not aligned to 8", tilingDataSize),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingDataSize > context_->GetRawTilingData()->GetCapacity(),
                    CUBE_INNER_ERR_REPORT(opName_, "tiling data size[%zu bytes] exceeds capacity[%zu bytes]",
                                          tilingDataSize, context_->GetRawTilingData()->GetCapacity()),
                    return ge::GRAPH_FAILED);
    uint32_t dstStride = tilingData_.get_baseM() / blockSize_; // 为load3d的dstStride做截断保护
    OP_TILING_CHECK(dstStride > MAX_UINT16,
                    CUBE_INNER_ERR_REPORT(opName_, "dstStride[%u] exceeds max uint16 value[%u]", dstStride,
                                          static_cast<uint32_t>(MAX_UINT16)),
                    return ge::GRAPH_FAILED);
    context_->SetBlockDim(tilingData_.get_coreNum());
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    // kernel使用CrossCoreSetFlag接口的模式0，建议开启batchmode模式，使算子独占全部所需核资源，否则多流场景可能导致死锁
    context_->SetScheduleMode(1);

    return ge::GRAPH_SUCCESS;
}

// ============================== 二、形状/属性/数据类型解析 ==============================
ge::graphStatus Conv3DBackpropInputV2BaseTiling::GetShapeAttrsInfoBase()
{
    opName_ = context_->GetNodeName();
    if (!IsArchAfter35(context_) && !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }
    if (SetCoreMemSizeInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(!GetShapeFormatInfo(), CUBE_INNER_ERR_REPORT(opName_, "failed to get shape format info"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!AnalyzeDtype(), CUBE_INNER_ERR_REPORT(opName_, "fail to analyze context info"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::GetPublicShapeAttrsInfo()
{
    // 输入输出 dtype校验等
    if (Conv3DBackpropInputV2BaseTiling::GetShapeAttrsInfoBase() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // input attribute 支持判断 （stride dilation）
    if (!SetRunInfoToV2(context_, runInfo_, opType_)) {
        OP_LOGE(context_->GetNodeName(), "SetRunInfoToV2 failed");
        return ge::GRAPH_FAILED;
    }

    auto biasShape = context_->GetOptionalInputShape(BIAS_INDEX);
    auto scale0Shape = context_->GetOptionalInputShape(SCALE0_INDEX);
    const auto scale1Shape = opType_ == optiling::OpTypeV2::kExtendConvTransposeV2 ?
                                 context_->GetOptionalInputShape(SCALE1_INDEX) :
                                 nullptr;
    hasBiasFlag_ = biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0;
    if (scale0Shape != nullptr && scale0Shape->GetStorageShape().GetShapeSize() != 0) {
        runInfo_.quantMode0 = scale0Shape->GetStorageShape().GetDim(0) == 1 ?
                                  static_cast<uint8_t>(QuantMode::SCALAR_QUANT) :
                                  static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
    }
    if (scale1Shape != nullptr && scale1Shape->GetStorageShape().GetShapeSize() != 0) {
        runInfo_.quantMode1 = scale1Shape->GetStorageShape().GetDim(0) == 1 ?
                                  static_cast<uint8_t>(QuantMode::SCALAR_QUANT) :
                                  static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
    }

    const auto offset = context_->GetAttrs()->GetAttrPointer<int64_t>(OFFSET_X_INDEX);
    runInfo_.offsetX = (offset != nullptr) ? static_cast<int8_t>(*offset) : 0;
    runInfo_.fixedShiftVal = 0;
    if (IsSocVersionFuse(context_)) {
        SetFuseTilingRunInfo();
    }
    blockSize_ = BYTE_BLOCK / runInfo_.b_dtype_bytes;
    dtypeByteL0a_ = runInfo_.a_dtype_bytes;
    dtypeByteL0b_ = runInfo_.b_dtype_bytes;
    dtypeByteL0c_ = runInfo_.c_dtype_bytes;

    coreNum_ = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->core_num;
    OP_TILING_CHECK(
        coreNum_ <= 0,
        CUBE_INNER_ERR_REPORT(this->opName_,
                              "Failed to get valid core number from platform information. core num: %d, it must be "
                              "greater than 0",
                              coreNum_),
        return ge::GRAPH_FAILED);
    SetRunInfoTiling(tilingData_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::SetCoreMemSizeInfo()
{
    OP_TILING_CHECK(context_ == nullptr, CUBE_INNER_ERR_REPORT(this->opName_, "context is null"),
                    return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(this->opName_, "platformInfoPtr is null"),
                    return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0_ab_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0_c_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ub_size);

    OP_LOGD(opName_, "L0ab size:%lu bytes, L0c size:%lu bytes, L1 size:%lu bytes, UB size:%lu bytes",
            platformInfo_.l0_ab_size, platformInfo_.l0_c_size, platformInfo_.l1_size, platformInfo_.ub_size);
    return ge::GRAPH_SUCCESS;
}

bool Conv3DBackpropInputV2BaseTiling::GetShapeFormatInfo()
{
    size_t aMatrixIndex = OUTPUT_BP_INDEX;
    size_t bMatrixIndex = FILTER_INDEX;

    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
        opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        aMatrixIndex = FILTER_INDEX;
        bMatrixIndex = OUTPUT_BP_INDEX;
    }

    const auto out_backprop_desc = context_->GetInputDesc(aMatrixIndex);
    OP_TILING_CHECK(out_backprop_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "out_backprop_desc is null"),
                    return false);
    runInfo_.outBackpropFormat = out_backprop_desc->GetStorageFormat();

    const auto filter_desc = context_->GetInputDesc(bMatrixIndex);
    OP_TILING_CHECK(filter_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "filter_desc is null"), return false);
    runInfo_.filterFormat = filter_desc->GetStorageFormat();

    const auto y_desc = context_->GetOutputDesc(Y_INDEX);
    OP_TILING_CHECK(y_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "y_desc is null"), return false);
    runInfo_.yFormat = y_desc->GetStorageFormat();
    return true;
}

void Conv3DBackpropInputV2BaseTiling::SetFuseTilingRunInfo()
{
    const auto fixedShiftVal = context_->GetAttrs()->GetAttrPointer<int64_t>(FIXED_SHIFT_VAL_INDEX);
    const bool isInt8Weight = runInfo_.b_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8);
    const bool isA16W8 = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_FLOAT16) && isInt8Weight;
    const bool isFp16 = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                        runInfo_.b_dtype_bytes == ge::GetSizeByDataType(ge::DT_FLOAT16);
    const bool isExtendConvTranspose = opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                                       opType_ == optiling::OpTypeV2::kExtendConvTransposeV2;
    const auto fixedShiftValDefault = isInt8Weight ? DEFAULT_FIXED_SHIFT_VAL_A16W8 : DEFAULT_FIXED_SHIFT_VAL;
    int64_t fixedShiftValMin = 1;
    int64_t fixedShiftValMax = static_cast<int64_t>(fixedShiftValDefault);
    if (isExtendConvTranspose) {
        if (isA16W8) {
            fixedShiftValMin = EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MIN_A16W8;
            fixedShiftValMax = EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MAX_A16W8;
        } else if (isFp16) {
            fixedShiftValMin = EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MIN_FP16;
            fixedShiftValMax = EXTEND_CONV_TRANSPOSE_FIXED_SHIFT_VAL_MAX_FP16;
        }
    }
    if (fixedShiftVal == nullptr || *fixedShiftVal < fixedShiftValMin || *fixedShiftVal > fixedShiftValMax) {
        runInfo_.fixedShiftVal = fixedShiftValDefault;
    } else {
        runInfo_.fixedShiftVal = static_cast<uint8_t>(*fixedShiftVal);
    }

    if (opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        const auto dualOutput = context_->GetAttrs()->GetAttrPointer<bool>(DUAL_OUTPUT_EXTEND_CONV_TRANSPOSE_INDEX);
        hasDualOutput_ = dualOutput != nullptr && *dualOutput;
        tilingData_.set_dualOutput(hasDualOutput_);
    }
}

bool Conv3DBackpropInputV2BaseTiling::AnalyzeDtype() const
{
    size_t inputSizeIndex = INPUT_SIZE_INDEX;
    size_t outputBackpropIndex = OUTPUT_BP_INDEX;
    size_t filterIndex = FILTER_INDEX;

    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
        opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        outputBackpropIndex = FILTER_INDEX;
        filterIndex = OUTPUT_BP_INDEX;
    }
    OP_TILING_CHECK(
        context_->GetInputDesc(outputBackpropIndex) == nullptr || context_->GetInputDesc(filterIndex) == nullptr ||
            context_->GetOutputDesc(Y_INDEX) == nullptr || context_->GetInputDesc(inputSizeIndex) == nullptr,
        CUBE_INNER_ERR_REPORT(opName_, "failed to get out_backprop/filter/y/input_size tensor desc from context"),
        return false);

    ge::DataType outputBackpropDtype = context_->GetInputDesc(outputBackpropIndex)->GetDataType();
    ge::DataType filterDtype = context_->GetInputDesc(filterIndex)->GetDataType();
    ge::DataType inputSizeDtype = context_->GetInputDesc(inputSizeIndex)->GetDataType();
    ge::DataType yDtype = context_->GetOutputDesc(Y_INDEX)->GetDataType();

    DtypeFlags flags = ComputeDtypeFlags(outputBackpropDtype, filterDtype, yDtype);
    if (IsSocVersionFuse(context_)) {
        OP_TILING_CHECK(!AnalyzeFuseDtype(flags, outputBackpropDtype, filterDtype, yDtype),
                        CUBE_INNER_ERR_REPORT(opName_, "check dtype failed!"), return false);
    } else {
        OP_TILING_CHECK(!flags.hif8flag && !flags.fp8e4m3flag && !flags.bf16flag && !flags.f16flag && !flags.f32flag &&
                            !flags.int8flag,
                        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                            opName_, "out_backprop, filter and y",
                            (ge::TypeUtils::DataTypeToSerialString(outputBackpropDtype) + ", " +
                             ge::TypeUtils::DataTypeToSerialString(filterDtype) + " and " +
                             ge::TypeUtils::DataTypeToSerialString(yDtype))
                                .c_str(),
                            "The dtypes of out_backprop, filter and y must be within the range {DT_HIFLOAT8, "
                            "DT_FLOAT8_E4M3FN, DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT8}"),
                        return false);
    }

    OP_TILING_CHECK(
        (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
         opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) &&
            inputSizeDtype != ge::DT_INT32 && inputSizeDtype != ge::DT_INT64,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "input_size",
                                              ge::TypeUtils::DataTypeToSerialString(inputSizeDtype).c_str(),
                                              "The dtype of input_size must be within the range {DT_INT32, DT_INT64}"),
        return false);
    if (!CheckDtypeFormatAttrs(outputBackpropIndex, filterIndex, flags.hif8flag, flags.fp8e4m3flag)) {
        return false;
    }
    return true;
}

DtypeFlags Conv3DBackpropInputV2BaseTiling::ComputeDtypeFlags(const ge::DataType outputBackpropDtype,
                                                              const ge::DataType filterDtype,
                                                              const ge::DataType yDtype) const
{
    DtypeFlags flags;
    flags.hif8flag = outputBackpropDtype == ge::DT_HIFLOAT8 && filterDtype == ge::DT_HIFLOAT8 &&
                     yDtype == ge::DT_HIFLOAT8;
    flags.fp8e4m3flag = outputBackpropDtype == ge::DT_FLOAT8_E4M3FN && filterDtype == ge::DT_FLOAT8_E4M3FN &&
                        yDtype == ge::DT_FLOAT8_E4M3FN;
    flags.bf16flag = outputBackpropDtype == ge::DT_BF16 && filterDtype == ge::DT_BF16 && yDtype == ge::DT_BF16;
    flags.f16flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_FLOAT16 && yDtype == ge::DT_FLOAT16;
    flags.f32flag = outputBackpropDtype == ge::DT_FLOAT && filterDtype == ge::DT_FLOAT && yDtype == ge::DT_FLOAT;
    flags.int8flag = outputBackpropDtype == ge::DT_INT8 && filterDtype == ge::DT_INT8 &&
                     (yDtype == ge::DT_FLOAT16 || yDtype == ge::DT_INT8);
    flags.a16w8flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_INT8 &&
                      (yDtype == ge::DT_INT8 || yDtype == ge::DT_FLOAT16);
    flags.f16int8flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_FLOAT16 && yDtype == ge::DT_INT8;
    return flags;
}

bool Conv3DBackpropInputV2BaseTiling::AnalyzeFuseDtype(const DtypeFlags flags, const ge::DataType outputBackpropDtype,
                                                       const ge::DataType filterDtype, const ge::DataType yDtype) const
{
    if (!IsSocVersionFuse(context_)) {
        return true;
    }
    OP_TILING_CHECK(!flags.f16flag && !flags.int8flag && !flags.f16int8flag && !flags.a16w8flag,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        opName_, "out_backprop, filter and y",
                        (ge::TypeUtils::DataTypeToSerialString(outputBackpropDtype) + ", " +
                         ge::TypeUtils::DataTypeToSerialString(filterDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(yDtype))
                            .c_str(),
                        "The dtypes of out_backprop, filter and y must be within the range {DT_FLOAT16, DT_INT8}"),
                    return false);
    return true;
}

bool Conv3DBackpropInputV2BaseTiling::CheckDtypeFormatAttrs(size_t aMatrixesIndex, size_t bMatrixesIndex, bool hif8flag,
                                                            bool fp8e4m3flag) const
{
    const auto out_backprop_desc = context_->GetInputDesc(aMatrixesIndex);
    const auto filter_desc = context_->GetInputDesc(bMatrixesIndex);
    const auto y_desc = context_->GetOutputDesc(Y_INDEX);
    bool isFormatNotDn = runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
                         runInfo_.yFormat != ge::FORMAT_NCDHW;

    OP_TILING_CHECK(
        (hif8flag || fp8e4m3flag) && isFormatNotDn,
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            opName_, "out_backprop, filter and y",
            (ge::TypeUtils::FormatToSerialString(runInfo_.outBackpropFormat) + ", " +
             ge::TypeUtils::FormatToSerialString(runInfo_.filterFormat) + " and " +
             ge::TypeUtils::FormatToSerialString(runInfo_.yFormat))
                .c_str(),
            ("The formats of out_backprop, filter and y must be NCDHW, when the current output_backprop_dtype is " +
             ge::TypeUtils::DataTypeToSerialString(out_backprop_desc->GetDataType()) + ", filter_dtype is " +
             ge::TypeUtils::DataTypeToSerialString(filter_desc->GetDataType()) + ", y_dtype is " +
             ge::TypeUtils::DataTypeToSerialString(y_desc->GetDataType()))
                .c_str()),
        return false);

    return true;
}

bool Conv3DBackpropInputV2BaseTiling::IsLoadB1FractalZ() const
{
    // A16W8 fractal_z
    const bool isA16W8 = dtypeByteL0a_ == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                         dtypeByteL0b_ == ge::GetSizeByDataType(ge::DT_INT8);
    return IsSocVersionFuse(context_) && isA16W8 &&
           static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) == ge::FORMAT_FRACTAL_Z;
}

ge::graphStatus Conv3DBackpropInputV2BaseTiling::GetLargeHkWkTilingMode()
{
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    uint32_t minBaseN = BLOCK_CUBE;
    uint32_t minBaseM = MAX_BASE_MN;
    int32_t curHo = CalFmapH(minBaseM);
    // A1 实际展开宽度为 (dedy_w-1)*stride_w+1
    uint64_t a1WoExpand = static_cast<uint64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1;
    uint64_t minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo * a1WoExpand * blockSize_;
    uint64_t minB1Size = static_cast<uint64_t>(dtypeByteL0b_) * tilingRunInfo_.lenHkWkC0 * minBaseN;
    if ((minA1Size + minB1Size) <= platformInfo_.l1_size && runInfo_.backprop_pad_l <= PAD_DIM_UP &&
        bpPadRight <= PAD_DIM_UP && runInfo_.backprop_pad_u <= PAD_DIM_UP && runInfo_.backprop_pad_d <= PAD_DIM_UP &&
        runInfo_.dilation_h <= PAD_DIM_UP && runInfo_.dilation_w <= PAD_DIM_UP) {
        tilingRunInfo_.tilingHkWkMode = NO_TILING_HWK;
        if (runInfo_.stride_d > runInfo_.kernel_d) {
            runInfo_.initOutputFlag = 1; // 存在跳过场景，默认开启清零
        }
        return ge::GRAPH_SUCCESS;
    }

    runInfo_.initOutputFlag = 1; // 存在跳过场景，默认开启清零
    minB1Size /= runInfo_.kernel_h;
    curHo = CalFmapH(minBaseM, true);
    minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo * a1WoExpand * blockSize_;
    if ((minA1Size + minB1Size) <= platformInfo_.l1_size && runInfo_.dilation_w <= PAD_DIM_UP &&
        runInfo_.backprop_pad_l <= PAD_DIM_UP && bpPadRight <= PAD_DIM_UP) {
        tilingRunInfo_.tilingHkWkMode = TILING_HK;
        tilingRunInfo_.lenHkWkC0 = runInfo_.kernel_w * tilingRunInfo_.k0;
        // kernel_h是单独的循环，不算在L0的K值上
        tilingRunInfo_.kValue = runInfo_.kernel_w * runInfo_.dedy_cout1_g * tilingRunInfo_.k0;
    } else {
        tilingRunInfo_.tilingHkWkMode = TILING_HK_WK;
        tilingRunInfo_.lenHkWkC0 = tilingRunInfo_.k0;
        // kernel_h kernel_w是单独的循环，不算在L0的K值上
        tilingRunInfo_.kValue = runInfo_.dedy_cout1_g * tilingRunInfo_.k0;
    }

    return ge::GRAPH_SUCCESS;
}

bool Conv3DBackpropInputV2BaseTiling::CheckC04Enable()
{
    if (runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
        runInfo_.yFormat != ge::FORMAT_NCDHW || tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK ||
        static_cast<int32_t>(dtypeByteL0b_) != ge::GetSizeByDataType(ge::DT_BF16) ||
        static_cast<uint32_t>(runInfo_.dedy_cout) > C04_COUT_SIZE ||
        (runInfo_.kernel_h == 1 && runInfo_.kernel_w == 1) || runInfo_.stride_h != 1 || runInfo_.stride_w != 1 ||
        runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1 || (runInfo_.dedy_h == 1 && runInfo_.dedy_w == 1) ||
        groupConvMode_ == TILING_GROUP_MODE_ENLARGE) { // 先不让 ASKJ_float16_net_ID_0001 走进来
        return false;
    }

    int64_t c04HalfUbSize = (platformInfo_.ub_size - Ops::Base::GetVRegSize(context_) -
                             (Ops::Base::GetVRegSize(context_) >> 3) - ONE_BLOCK_SIZE) >>
                            1;
    if (IsSocVersion960() && static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_BF16)) {
        c04HalfUbSize = 131072; // 131072: (65535 + 1) * sizeof(bfloat16), 16bit情况下 vgather
                                // index能取到的最大值为65535
    }
    int64_t minNdUbSize = static_cast<int64_t>(C04_COUT_SIZE) * BLOCK_CUBE * runInfo_.kernel_d * runInfo_.kernel_h *
                          runInfo_.kernel_w * dtypeByteL0b_;
    int64_t minNzUbSize = Ops::Base::CeilAlign(
                              static_cast<int64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * C04_COUT_SIZE,
                              static_cast<int64_t>(blockSize_)) *
                          BLOCK_CUBE * dtypeByteL0b_;
    if (minNdUbSize > c04HalfUbSize || minNzUbSize > c04HalfUbSize) {
        return false;
    }

    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    if (bpPadRight < 0 || runInfo_.backprop_pad_l < 0) {
        return false;
    }

    OP_LOGD(opName_, "Enable c04 optimization");
    return true;
}

int32_t Conv3DBackpropInputV2BaseTiling::CalFmapH(const int32_t& mL1Size, bool isL1SplitHk) const
{
    int32_t hiCal;
    if (mL1Size % runInfo_.dedx_w == 0 || runInfo_.dedx_w % mL1Size == 0) {
        hiCal = Ops::Base::CeilDiv(mL1Size, runInfo_.dedx_w);
    } else if (mL1Size > runInfo_.dedx_w) {
        hiCal = mL1Size / runInfo_.dedx_w + FMAP_H_NUM;
    } else {
        hiCal = FMAP_H_NUM;
    }
    // L1不加载完整地HK时，此时只加载hk=1地数据，因此无需dilation膨胀
    int32_t khDilation = isL1SplitHk ? 1 : (runInfo_.kernel_h - 1) * runInfo_.dilation_h + 1;
    int32_t hoCal = (hiCal - 1) + khDilation;
    int64_t hoExpand = static_cast<int64_t>(runInfo_.dedy_h - 1) * runInfo_.stride_h + 1;
    return static_cast<int32_t>(std::min(static_cast<int64_t>(hoCal), hoExpand));
}

void Conv3DBackpropInputV2BaseTiling::SetGroupConvMode(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    if (dxt.get_enlarge() == 1) {
        groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    } else {
        groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
    }
}

// ============================== 三、平台/SoC 查询与容量工具 ==============================
bool Conv3DBackpropInputV2BaseTiling::IsSocVersion950() const
{
    return context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch == NpuArch::DAV_3510;
}

bool Conv3DBackpropInputV2BaseTiling::IsSocVersion960() const
{
    return context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch == NpuArch::DAV_9201 ||
           context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch == NpuArch::DAV_9202;
}

uint64_t Conv3DBackpropInputV2BaseTiling::GetCVRation()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    uint64_t aivCoreCount = ascendcPlatform.GetCoreNumAiv();
    uint64_t aicCoreCount = static_cast<uint64_t>(context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->core_num);
    if (aicCoreCount && (aivCoreCount >= aicCoreCount)) {
        return aivCoreCount / aicCoreCount;
    }
    return AIV_AIC_RATIO_2; // v100, v120 V:C = 2:1
}

bool Conv3DBackpropInputV2BaseTiling::CheckVectorCoreNum()
{
    if (!IsArchAfter35(context_)) {
        return true;
    }

    // 如果tiling策略不需要用到V核，直接返回true
    if (!NeedVectorCore()) {
        return true;
    }

    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(opName_, "platformInfoPtr is null"), return false);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t aivCoreCount = ascendcPlatform.GetCoreNumAiv();
    uint64_t aicCoreCount = ascendcPlatform.GetCoreNumAic();
    if (aicCoreCount == 0) {
        OP_LOGE(opName_, "CheckVectorCoreNum failed, aicCoreCount is 0, expected greater than 0");
        return false;
    }
    uint64_t aivAicRatio = AIV_AIC_RATIO_1;
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510) {
        aivAicRatio = AIV_AIC_RATIO_2;
    }
    if (aivCoreCount < aicCoreCount * aivAicRatio) {
        OP_LOGE(opName_,
                "CheckVectorCoreNum failed, aivCoreCount[%lu] and aicCoreCount[%lu] ratio is less than [%lu]:1",
                aivCoreCount, aicCoreCount, aivAicRatio);
        return false;
    }
    return true;
}

bool Conv3DBackpropInputV2BaseTiling::NeedVectorCore()
{
    if (groupConvMode_ == TILING_GROUP_MODE_ENLARGE || kernelSplitMode_ != 0 || loadB1Condition_ == ENABLE_C04 ||
        tilingRunInfo_.enableVecTransFlag || runInfo_.initOutputFlag == 1 || tilingRunInfo_.useUbAccumForSplitK == 1) {
        return true;
    }

    return false;
}

size_t Conv3DBackpropInputV2BaseTiling::GetSysWorkspaceSize()
{
    if (IsSocVersionFuse(context_)) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        return static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    }
    return 0;
}

bool Conv3DBackpropInputV2BaseTiling::CheckL0Size(uint32_t baseM, uint32_t baseN, uint32_t baseK, uint32_t l0Pbuffer)
{
    uint64_t l0aSize = static_cast<uint64_t>(baseM) * baseK * dtypeByteL0a_ * l0Pbuffer;
    uint64_t l0bSize = static_cast<uint64_t>(baseN) * baseK * dtypeByteL0b_ * l0Pbuffer;
    return l0aSize <= platformInfo_.l0_ab_size && l0bSize <= platformInfo_.l0_ab_size;
}

// ============================== 四、知识库(KB)回放 ==============================
bool Conv3DBackpropInputV2BaseTiling::GetTilingFromRepo()
{
    std::shared_ptr<tuningtiling::TuningTilingDef> tuningTiling = GetKnowledgeTiling();
    if (tuningTiling == nullptr) {
        return false;
    }

    auto tunerTiling = std::static_pointer_cast<tuningtiling::Conv3DBackpropInputTunerTiling>(tuningTiling);
    if (tunerTiling == nullptr) {
        return false;
    }

    TranslateRunInfoData();
    TranslateTilingData(tunerTiling);
    TranslateTilingRunInfo(tunerTiling);
    ApplyRepoSceneContract();
    tilingData_.set_enableLocalW(static_cast<uint8_t>(loadB1Condition_ == ENABLE_LOCAL_W));
    // 调优库恢复路径: 用恢复后的 tilingData_ 重算准入
    tilingData_.set_enableDxPrefetch(CalcDxPrefetchFlags());
    std::fill_n(tilingData_.get_reserved(), RESERVED_SIZE, uint8_t{0});
    tilingData_.set_polyphaseMode(0);
    tilingData_.set_polyphaseStrategy(0);
    tilingData_.set_polyphaseDense(0);
    tilingData_.set_polyphaseDualAiv(0);
    tilingData_.set_polyphaseBulkFilter(0);
    return true;
}

void Conv3DBackpropInputV2BaseTiling::ApplyRepoSceneContract()
{
    // 仅融合 SoC 生效；非融合版本维持原有回放口径——loadB1FractalZ 恒为 0、分组模式仅由 enlarge 决定，
    if (!IsSocVersionFuse(context_)) {
        tilingData_.set_loadB1FractalZ(0);
        if (tilingData_.get_enlarge() == 1) {
            groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
        } else {
            groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
        }
        return;
    }
    tilingData_.set_loadB1FractalZ(IsLoadB1FractalZ());
    // small_kernel 条目固定 ORIGIN 分组（多组由 FZ 物理段承接，不走 ENLARGE 机制）。
    if (tilingData_.get_enlarge() == 1 || loadB1Condition_ == ENABLE_SMALL_KERNEL) {
        groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    } else {
        groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
    }
}

std::shared_ptr<tuningtiling::TuningTilingDef> Conv3DBackpropInputV2BaseTiling::GetKnowledgeTiling()
{
    std::shared_ptr<void> inputArgs = nullptr;
    std::size_t inputArgsSize = 0;
    if (!GetTilingInputArgs(inputArgs, inputArgsSize)) {
        return nullptr;
    }

    std::shared_ptr<tuningtiling::TuningTilingDef> tuningTiling = nullptr;
    auto compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    OP_TILING_CHECK(compileInfo == nullptr, CUBE_INNER_ERR_REPORT("Conv3DBackpropInputV2", "compileInfo is null"),
                    return nullptr);
    const std::string& socVersion = compileInfo->soc_version;
    const std::string& socVersionFuse = "FUSE";

    OP_LOGD(context_, "socVersion = %s, coreNum_ = %d", socVersion.c_str(), coreNum_);
    uint32_t ret = -1;
    if (IsSocVersionFuse(context_)) {
        ret = Ops::NN::QueryBank(inputArgs.get(), inputArgsSize, "ExtendConvTranspose", socVersionFuse, coreNum_,
                                 tuningTiling);
    } else {
        ret = Ops::NN::QueryBank(inputArgs.get(), inputArgsSize, "Conv3DBackpropInputV2", socVersion, coreNum_,
                                 tuningTiling);
    }
    if (ret != 0) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: get tiling from knowledge_tiling failed, ret = %d.", ret);
        return nullptr;
    }
    if (tuningTiling == nullptr) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: get tiling from knowledge_tiling failed, tuningTiling is null.");
        return nullptr;
    }

    return tuningTiling;
}

bool Conv3DBackpropInputV2BaseTiling::GetTilingInputArgs(std::shared_ptr<void>& inputArgs, std::size_t& inputArgsSize)
{
    std::shared_ptr<tuningtiling::Conv3DBackpropInputArgs> conv3DBackpropInput = nullptr;
    try {
        conv3DBackpropInput = std::make_shared<tuningtiling::Conv3DBackpropInputArgs>();
    } catch (const std::bad_alloc& e) {
        OP_LOGD(context_, "Failed to allocate memory for Conv3DBackpropInputArgs, error: %s", e.what());
        return false;
    }

    conv3DBackpropInput->batch_n = runInfo_.batch_n;
    conv3DBackpropInput->groups = runInfo_.groups;
    conv3DBackpropInput->dedx_d = runInfo_.dedx_d;
    conv3DBackpropInput->dedx_cin = runInfo_.dedx_cin;
    conv3DBackpropInput->dedx_h = runInfo_.dedx_h;
    conv3DBackpropInput->dedx_w = runInfo_.dedx_w;
    conv3DBackpropInput->dedy_d = runInfo_.dedy_d;
    conv3DBackpropInput->dedy_cout = runInfo_.dedy_cout;
    conv3DBackpropInput->dedy_h = runInfo_.dedy_h;
    conv3DBackpropInput->dedy_w = runInfo_.dedy_w;
    conv3DBackpropInput->kernel_d = runInfo_.kernel_d;
    conv3DBackpropInput->kernel_h = runInfo_.kernel_h;
    conv3DBackpropInput->kernel_w = runInfo_.kernel_w;
    conv3DBackpropInput->stride_d = runInfo_.stride_d;
    conv3DBackpropInput->stride_h = runInfo_.stride_h;
    conv3DBackpropInput->stride_w = runInfo_.stride_w;
    conv3DBackpropInput->pad_h = runInfo_.pad_h;
    conv3DBackpropInput->pad_t = runInfo_.pad_t;
    conv3DBackpropInput->pad_u = runInfo_.pad_u;
    conv3DBackpropInput->pad_d = runInfo_.pad_d;
    conv3DBackpropInput->pad_l = runInfo_.pad_l;
    conv3DBackpropInput->pad_r = runInfo_.pad_r;
    conv3DBackpropInput->dilation_d = runInfo_.dilation_d;
    conv3DBackpropInput->dilation_h = runInfo_.dilation_h;
    conv3DBackpropInput->dilation_w = runInfo_.dilation_w;
    conv3DBackpropInput->backprop_pad_h = runInfo_.backprop_pad_h;
    conv3DBackpropInput->backprop_pad_t = runInfo_.backprop_pad_t;
    conv3DBackpropInput->backprop_pad_u = runInfo_.backprop_pad_u;
    conv3DBackpropInput->backprop_pad_d = runInfo_.backprop_pad_d;
    conv3DBackpropInput->backprop_pad_l = runInfo_.backprop_pad_l;
    conv3DBackpropInput->backprop_pad_r = runInfo_.backprop_pad_r;
    conv3DBackpropInput->hf32_flag = runInfo_.hf32_flag;
    conv3DBackpropInput->a_dtype_bytes = runInfo_.a_dtype_bytes;
    conv3DBackpropInput->b_dtype_bytes = runInfo_.b_dtype_bytes;
    conv3DBackpropInput->c_dtype_bytes = runInfo_.c_dtype_bytes;
    conv3DBackpropInput->outBackpropFormat = runInfo_.outBackpropFormat;
    conv3DBackpropInput->filterFormat = runInfo_.filterFormat;
    conv3DBackpropInput->yFormat = runInfo_.yFormat;

    inputArgs = conv3DBackpropInput;
    inputArgsSize = sizeof(tuningtiling::Conv3DBackpropInputArgs);

    return true;
}

void Conv3DBackpropInputV2BaseTiling::TranslateRunInfoData()
{
    auto& dxt = tilingData_;
    dxt.set_hf32Flag(runInfo_.hf32_flag);
    dxt.set_batch(runInfo_.batch_n);
    dxt.set_cin(runInfo_.dedx_cin);
    dxt.set_cout(runInfo_.dedy_cout);
    dxt.set_dout(runInfo_.dedy_d);
    dxt.set_ho(runInfo_.dedy_h);
    dxt.set_wo(runInfo_.dedy_w);
    dxt.set_di(runInfo_.dedx_d);
    dxt.set_hi(runInfo_.dedx_h);
    dxt.set_wi(runInfo_.dedx_w);
    dxt.set_dk(runInfo_.kernel_d);
    dxt.set_hk(runInfo_.kernel_h);
    dxt.set_wk(runInfo_.kernel_w);
    dxt.set_group(runInfo_.real_g);
    dxt.set_oriGroup(runInfo_.groups);
    dxt.set_strideD(runInfo_.stride_d);
    dxt.set_strideH(runInfo_.stride_h);
    dxt.set_strideW(runInfo_.stride_w);
    dxt.set_padFront(runInfo_.pad_h);
    dxt.set_padUp(runInfo_.pad_u);
    dxt.set_padLeft(runInfo_.pad_l);
    dxt.set_dilationD(runInfo_.dilation_d);
    dxt.set_dilationH(runInfo_.dilation_h);
    dxt.set_dilationW(runInfo_.dilation_w);
}

void Conv3DBackpropInputV2BaseTiling::TranslateTilingData(
    std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling)
{
    auto& dxt = tilingData_;
    dxt.set_al0Pbuffer(tunerTiling->al0Pbuffer);
    dxt.set_bl0Pbuffer(tunerTiling->bl0Pbuffer);
    dxt.set_cl0Pbuffer(tunerTiling->cl0Pbuffer);
    dxt.set_al1Pbuffer(tunerTiling->al1Pbuffer);
    dxt.set_bl1Pbuffer(tunerTiling->bl1Pbuffer);
    dxt.set_iterateOrder(tunerTiling->iterateOrder);
    dxt.set_c0(tunerTiling->c0);
    dxt.set_c0BitsA(tunerTiling->c0BitsA);
    dxt.set_c0BitsB(tunerTiling->c0BitsB);
    dxt.set_enlarge(tunerTiling->enlarge);
    dxt.set_initOutputFlag(tunerTiling->initOutputFlag);
    dxt.set_isBiasFullLoad(tunerTiling->isBiasFullLoad);
    dxt.set_enableVecTrans(tunerTiling->enableVecTrans);
    dxt.set_enableFullLoad(tunerTiling->enableFullLoad);
    dxt.set_cinG(tunerTiling->cinG);
    dxt.set_coutG(tunerTiling->coutG);
    dxt.set_cout1(tunerTiling->cout1);
    dxt.set_cout1G(tunerTiling->cout1G);
    dxt.set_backpropPadUp(tunerTiling->backpropPadUp);
    dxt.set_backpropPadDown(tunerTiling->backpropPadDown);
    dxt.set_backpropPadLeft(tunerTiling->backpropPadLeft);
    dxt.set_backpropPadRight(tunerTiling->backpropPadRight);
    dxt.set_singleCoreCout(tunerTiling->singleCoreCout);
    dxt.set_singleCoreCin(tunerTiling->singleCoreCin);
    dxt.set_singleCoreDin(tunerTiling->singleCoreDin);
    dxt.set_baseM(tunerTiling->baseM);
    dxt.set_baseK(tunerTiling->baseK);
    dxt.set_baseN(tunerTiling->baseN);
    dxt.set_stepKa(tunerTiling->stepKa);
    dxt.set_stepKb(tunerTiling->stepKb);
    dxt.set_singleIterateDk(tunerTiling->singleIterateDk);
    dxt.set_singleCoreBatch(tunerTiling->singleCoreBatch);
    dxt.set_singleCoreM(tunerTiling->singleCoreM);
    dxt.set_kSegment(tunerTiling->kSegment);
    dxt.set_kSegmentTail(tunerTiling->kSegmentTail);
    dxt.set_kValueSegment(tunerTiling->kValueSegment);
    dxt.set_enableSplitK(tunerTiling->enableSplitK);
    dxt.set_useUbAccumForSplitK(tunerTiling->useUbAccumForSplitK);
    tilingData_.set_coreNum(tunerTiling->coreNum);
    tilingData_.set_kSCoutFullLoad(tunerTiling->kSCoutFullLoad);
    tilingData_.set_kSUseWorkSpace(tunerTiling->kSUseWorkSpace);
}

void Conv3DBackpropInputV2BaseTiling::TranslateTilingRunInfo(
    std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling)
{
    loadB1Condition_ = tunerTiling->loadB1Condition;
    loadB2Condition_ = tunerTiling->loadB2Condition;
    kernelSplitMode_ = tunerTiling->kernelSplitMode;
    usrSpaceSize = tunerTiling->usrSpaceSize;
    tilingRunInfo_.enableC04Flag = tunerTiling->enableC04Flag;
    tilingRunInfo_.enableFullLoadTiling = tunerTiling->enableFullLoadTiling;
    tilingRunInfo_.enableVecTransFlag = tunerTiling->enableVecTransFlag;
    tilingRunInfo_.enableSplitKernelFlag = tunerTiling->enableSplitKernelFlag;
    tilingRunInfo_.tilingHkWkMode = tunerTiling->tilingHkWkMode;
    tilingRunInfo_.enableSplitK = tunerTiling->enableSplitK;
    tilingRunInfo_.useUbAccumForSplitK = tunerTiling->useUbAccumForSplitK;
}

// ============================== 五、TilingData 字段设置 ==============================
void Conv3DBackpropInputV2BaseTiling::SetRunInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    // shape
    SetRunBaseShapeInfoTiling(dxt);
    dxt.set_enlarge(runInfo_.enlarge);
    dxt.set_group(runInfo_.real_g);
    dxt.set_oriGroup(runInfo_.groups);
    dxt.set_strideH(runInfo_.stride_h);
    dxt.set_strideW(runInfo_.stride_w);
    dxt.set_strideD(runInfo_.stride_d);
    dxt.set_padFront(runInfo_.pad_h);
    dxt.set_padUp(runInfo_.pad_u);
    dxt.set_padLeft(runInfo_.pad_l);
    SetBackpropPadInfo(dxt);

    dxt.set_dilationH(runInfo_.dilation_h);
    dxt.set_dilationW(runInfo_.dilation_w);
    dxt.set_dilationD(runInfo_.dilation_d);
    dxt.set_hf32Flag(runInfo_.hf32_flag);
    dxt.set_initOutputFlag(runInfo_.initOutputFlag);
    dxt.set_isBiasFullLoad(isBiasFullLoad_);
    dxt.set_singleIterateDk(singleIterateDk_);
    dxt.set_enRelu0(runInfo_.enRelu0);
    dxt.set_enRelu1(runInfo_.enRelu1);
    dxt.set_quantMode0(runInfo_.quantMode0);
    dxt.set_quantMode1(runInfo_.quantMode1);
    dxt.set_offsetX(runInfo_.offsetX);
    dxt.set_fixedShiftVal(runInfo_.fixedShiftVal);
}

void Conv3DBackpropInputV2BaseTiling::SetRunBaseShapeInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    dxt.set_batch(runInfo_.batch_n);
    dxt.set_cin(runInfo_.dedx_cin);
    dxt.set_cout(runInfo_.dedy_cout);
    dxt.set_cinG(runInfo_.dedx_cin_g);
    dxt.set_coutG(runInfo_.dedy_cout_g);
    dxt.set_cout1(runInfo_.dedy_cout1);
    dxt.set_cout1G(runInfo_.dedy_cout1_g);
    dxt.set_c0(blockSize_);

    if (dtypeByteL0a_ == BIT8_DATA_SIZE) {
        dxt.set_c0BitsA(F8_C0_BITS);
    } else if (dtypeByteL0a_ == FP32_DATA_SIZE) {
        dxt.set_c0BitsA(F32_C0_BITS);
    } else {
        dxt.set_c0BitsA(F16_C0_BITS);
    }

    if (dtypeByteL0b_ == BIT8_DATA_SIZE) {
        dxt.set_c0BitsB(F8_C0_BITS);
    } else if (dtypeByteL0b_ == FP32_DATA_SIZE) {
        dxt.set_c0BitsB(F32_C0_BITS);
    } else {
        dxt.set_c0BitsB(F16_C0_BITS);
    }

    dxt.set_ho(runInfo_.dedy_h);
    dxt.set_wo(runInfo_.dedy_w);
    dxt.set_dout(runInfo_.dedy_d);
    dxt.set_di(runInfo_.dedx_d);
    dxt.set_hi(runInfo_.dedx_h);
    dxt.set_wi(runInfo_.dedx_w);
    dxt.set_hk(runInfo_.kernel_h);
    dxt.set_wk(runInfo_.kernel_w);
    dxt.set_dk(runInfo_.kernel_d);
}

void Conv3DBackpropInputV2BaseTiling::SetBackpropPadInfo(optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    int64_t bpPadTail = runInfo_.dedx_d - (static_cast<int64_t>(runInfo_.dedy_d - 1) * runInfo_.stride_d + 1) +
                        (runInfo_.kernel_d - 1) * runInfo_.dilation_d - runInfo_.backprop_pad_h;
    OP_LOGD(opName_, "backprop tail pad: %ld, origin backprop_pad_t: %d", bpPadTail, runInfo_.backprop_pad_t);

    dxt.set_backpropPadUp(runInfo_.backprop_pad_u);
    dxt.set_backpropPadDown(runInfo_.backprop_pad_d);
    OP_LOGD(opName_, "backprop down pad: %ld", runInfo_.backprop_pad_d);

    dxt.set_backpropPadLeft(runInfo_.backprop_pad_l);
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    if (bpPadRight > PAD_DIM_UP) {
        dxt.set_backpropPadRight(runInfo_.backprop_pad_r);
    } else {
        dxt.set_backpropPadRight(static_cast<int32_t>(bpPadRight));
    }

    OP_LOGD(opName_, "backprop right pad: %ld, origin backprop_pad_r: %d", bpPadRight, runInfo_.backprop_pad_r);
}

void Conv3DBackpropInputV2BaseTiling::SetCommonTilingData(const CoreTilingParams& coreParams,
                                                          const L1TilingParams& l1Params,
                                                          const L0TilingParams& l0Params)
{
    optiling::Conv3DBackpropInputArch35TilingData& dxt = tilingData_;
    // singleCore
    dxt.set_singleCoreBatch(1);
    dxt.set_singleCoreDin(coreParams.singleCoreDin);

    dxt.set_singleCoreM(coreParams.singleCoreM);
    dxt.set_singleCoreCout(coreParams.singleCoreCout);
    dxt.set_singleCoreCin(coreParams.singleCoreCin);
    dxt.set_singleIterateDk(runInfo_.kernel_d);

    dxt.set_baseM(l0Params.baseM);
    dxt.set_baseK(l0Params.baseK);
    dxt.set_baseN(l0Params.baseN);
    dxt.set_stepKa(l1Params.stepKa);
    dxt.set_stepKb(l1Params.stepKb);

    dxt.set_al0Pbuffer(l0Params.al0Pbuffer); // 默认开
    dxt.set_bl0Pbuffer(l0Params.bl0Pbuffer); // 默认开
    dxt.set_cl0Pbuffer(l0Params.cl0Pbuffer);
    dxt.set_al1Pbuffer(l1Params.al1Pbuffer);
    dxt.set_bl1Pbuffer(l1Params.bl1Pbuffer);
    dxt.set_iterateOrder(l1Params.iterateOrder);
    dxt.set_enableVecTrans(tilingRunInfo_.enableVecTransFlag);
    dxt.set_enableFullLoad(tilingRunInfo_.enableFullLoadTiling);
    dxt.set_loadB1FractalZ(IsLoadB1FractalZ());
    dxt.set_enableLocalW(static_cast<uint8_t>(enableLocalWSplit_));
    // 预取位域须在 baseK/stepKb/pbuffer/singleCore* 均已 set_ 之后算 (本函数内上述字段在前)
    dxt.set_enableDxPrefetch(CalcDxPrefetchFlags());
    std::fill_n(dxt.get_reserved(), RESERVED_SIZE, uint8_t{0});
    dxt.set_polyphaseMode(0);
    dxt.set_polyphaseStrategy(0);
    dxt.set_polyphaseDense(0);
    dxt.set_polyphaseDualAiv(0);
    dxt.set_polyphaseBulkFilter(0);
    if (enableLocalWSplit_ || tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK || runInfo_.stride_d > runInfo_.kernel_d) {
        dxt.set_initOutputFlag(runInfo_.initOutputFlag);
    }
    dxt.set_isBiasFullLoad(l1Params.isBiasFullLoad);
}

void Conv3DBackpropInputV2BaseTiling::SetTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                                    const L0TilingParams& l0Params)
{
    SetCommonTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_kSCoutFullLoad(0);
    tilingData_.set_kSUseWorkSpace(0);

    tilingData_.set_enableSplitK(tilingRunInfo_.enableSplitK);
    tilingData_.set_kSegment(tilingRunInfo_.kSegment);
    tilingData_.set_kSegmentTail(tilingRunInfo_.kSegmentTail);
    tilingData_.set_kValueSegment(tilingRunInfo_.kValueSegment);
    tilingData_.set_useUbAccumForSplitK(tilingRunInfo_.useUbAccumForSplitK);

    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t totalCnt = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                        Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d), coreParams.singleCoreDin) *
                        Ops::Base::CeilDiv(hwI, coreParams.singleCoreM) *
                        Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    if (tilingRunInfo_.enableVecTransFlag) {
        uint64_t cntCoutCin1 = static_cast<uint64_t>(runInfo_.dedy_cout) *
                               Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin),
                                                  static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t tmpCnt = Ops::Base::CeilDiv(cntCoutCin1, GetCVRation()); // v100, v120 C:V=1:2
        totalCnt = std::max(totalCnt, tmpCnt); // vector需要的aiCoreNum和cube需要的aiCoreNum不一定一样，取大值
    }
    tilingData_.set_coreNum(std::min(totalCnt, static_cast<uint64_t>(coreNum_)));
}

// 读 tilingData_ 中已就位的字段(两条调用路径均已 set_/Translate 完毕)。
uint8_t Conv3DBackpropInputV2BaseTiling::CalcDxPrefetchFlags()
{
    // 仅 9201/9202 支持这些优化, 其他芯片全关
    if (!IsSocVersion960()) {
        return 0;
    }

    const bool isNoSplit = kernelSplitMode_ == 0;
    // 格式/类型约束, 与 kernel 侧对应模板的 static_assert 条件一致:
    // B1 直载 GM->L1, 非 C04, dedy 为 NCDHW/NDHWC, filter 非 int8
    const bool fmtOk = loadB1Condition_ == TPL_GM_TO_L1 && !tilingRunInfo_.enableC04Flag &&
                       (runInfo_.outBackpropFormat == ge::FORMAT_NCDHW ||
                        runInfo_.outBackpropFormat == ge::FORMAT_NDHWC) &&
                       runInfo_.b_dtype_bytes != INT8_DTYPE_BYTES;
    const bool tplOkV2 = isNoSplit && fmtOk && !IsLoadB1FractalZ();
    // 跨块预取仅 NO_SPLIT 模板支持: KS 模式的子 kernel 相位在块循环内推进,
    // kernel 侧的参数预计算与预取触发均未适配
    const bool tplOkXblk = isNoSplit && fmtOk;
    // ENLARGE / splitK / 负 W 方向 pad 时均不启用. L1 乒乓要求按路径区分:
    //   fullLoad: B1 为单缓冲全载 (K 方向单窗), V2 可用; 跨块 A1 预取仍要求 A1 双缓冲
    //   非 fullLoad: V2 与跨块预取均要求 A1/B1 双缓冲
    const bool rtBase = runInfo_.enlarge <= 1 && !tilingRunInfo_.enableSplitK && runInfo_.backprop_pad_l >= 0 &&
                        runInfo_.backprop_pad_r >= 0;
    const bool isFullLoad = tilingRunInfo_.enableFullLoadTiling;
    const bool rtOkV2 = rtBase &&
                        (isFullLoad || (tilingData_.get_al1Pbuffer() > 1 && tilingData_.get_bl1Pbuffer() > 1));
    const bool rtOkXblk = rtBase && tilingData_.get_al1Pbuffer() > 1 &&
                          (isFullLoad || tilingData_.get_bl1Pbuffer() > 1);
    const uint64_t kIter = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(tilingData_.get_baseK()));

    // 基本块总数与每核轮数, 与 kernel CalBasicBlockCnt 同式
    const uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    const uint64_t totalCnt = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                              Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d),
                                                 tilingData_.get_singleCoreDin()) *
                              Ops::Base::CeilDiv(hwI, tilingData_.get_singleCoreM()) *
                              Ops::Base::CeilDiv(tilingRunInfo_.nValue,
                                                 static_cast<uint64_t>(tilingData_.get_singleCoreCin()));
    const uint64_t usedCoreNum = std::min(totalCnt, static_cast<uint64_t>(coreNum_));
    const uint64_t calRound = usedCoreNum == 0 ? 0 : totalCnt / usedCoreNum;
    const uint64_t tailCnt = usedCoreNum == 0 ? 0 : totalCnt - calRound * usedCoreNum;
    const uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue,
                                             static_cast<uint64_t>(tilingData_.get_singleCoreCin()));
    const uint64_t mCnt = Ops::Base::CeilDiv(hwI, tilingData_.get_singleCoreM());

    // 每核 cube 计算时间 (us), 与 IsBetterSearchScheme 的引擎周期模型同式:
    //   每核 MAC 数 = 最多块数 * singleCoreM * singleCoreCin * kValue
    //   每周期 MAC 数 = BLOCK_CUBE^3 * 2 / B 元素字节数
    // fp32 未开 hf32 时周期数按 FP32_CUBE_CYCLE_RATIO 倍计.
    // 低于 CUBE_TIME_MIN_US 的用例执行时间由块入口的固定开销和指令缓存未命中主导,
    // 精简 K 循环与跨块预取不缩短执行时间, 均不启用.
    // 主频取平台信息中的 cube_freq (MHz); 平台信息未提供有效主频时无法估算, 不设下限.
    const uint64_t maxBlocksPerCore = calRound + (tailCnt > 0 ? 1 : 0);
    bool cubeTimeUnknown = true;
    uint64_t cubeTimeUs = 0;
    if (usedCoreNum != 0) {
        const uint64_t macsPerCore = maxBlocksPerCore * tilingData_.get_singleCoreM() *
                                     tilingData_.get_singleCoreCin() * tilingRunInfo_.kValue;
        uint64_t cubeCycles = macsPerCore /
                              (static_cast<uint64_t>(BLOCK_CUBE) * BLOCK_CUBE * BLOCK_CUBE * 2 / dtypeByteL0b_);
        if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_FLOAT) && !runInfo_.hf32_flag) {
            cubeCycles *= FP32_CUBE_CYCLE_RATIO;
        }
        // 平台参数在 tiling 方法内直接从平台信息读取
        std::string cubeFreqStr;
        fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
        if (platformInfo != nullptr && platformInfo->GetPlatformRes("AICoreSpec", "cube_freq", cubeFreqStr) &&
            !cubeFreqStr.empty() &&
            std::all_of(cubeFreqStr.begin(), cubeFreqStr.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            const uint64_t cubeFreqMHz = static_cast<uint64_t>(std::stoul(cubeFreqStr));
            if (cubeFreqMHz > 0) {
                cubeTimeUs = cubeCycles / cubeFreqMHz;
                cubeTimeUnknown = false;
            }
        }
    }
    const bool cubeEnough = cubeTimeUnknown || cubeTimeUs >= CUBE_TIME_MIN_US;

    uint8_t flags = 0;
    // bit0: 精简 K 循环. K 迭代次数过少时块入口的参数计算无法摊薄, 走通用循环
    if (tplOkV2 && rtOkV2 && kIter >= KFAST_MIN_KITER_HOST && cubeEnough) {
        flags |= DX_PREFETCH_BIT_V2;
    }
    // bit1: 跨块预取. 仅当至少有一个核处理两个及以上基本块时才有下一块可预取
    if (tplOkXblk && rtOkXblk && runInfo_.real_g == 1 && cubeEnough) {
        if (maxBlocksPerCore >= XBLK_MIN_BLOCKS_PER_CORE) {
            flags |= DX_PREFETCH_BIT_XBLK;
        }
    }
    // bit2: B1 跨块复用. 条件:
    //   a) B1 至多 DX_B1_KEEP_MAX_WINDOW 个窗口 (kIter <= DX_B1_KEEP_MAX_WINDOW * stepKb),
    //      kernel 以 b1KeepHead_/b1KeepG2_ 分别保存,
    //      更多窗口时前两个窗口所在槽会被后续窗口覆写
    //   b) kernel_d == 1: hk/wk 已折入 K 轴, B1 窗口内容只随 kd 变化
    //   c) 块内 m/n/din 均只迭代一次: 记录块的两个 B1 槽在块内保持占用, 再次迭代时 B1 装载无法分配槽位
    //   d) 相邻块的 B1 源偏移相同. 偏移只依赖 n 方向块索引 (CalBasicBlockOffset),
    //      块遍历顺序见 InitBasicBlockLoopDirect: n 为内层时相邻块 n 索引必不同;
    //      m 为内层 (LOOP_DNM) 时相邻块通常同 n, 但需逐块核对第 0 核的块序列
    //      (块索引 = j * usedCoreNum, 与 mCnt 不整除时可能跨组)
    //   e) 非 fullLoad: fullLoad 下 B1 为单缓冲全载, 跨块保留由 isB1FullLoadFlag_ 对应的逻辑处理
    //   f) kernel_h * kernel_w > 1 且 tilingKey 为 1 (NO_SPLIT 下即 loadB2Condition_ == B2_TRANSPOSE_AND_REVERSE):
    //      跨块复用仅在该模板的 2D kernel 形态下启用, 其余模板与 1x1 形态下不缩短执行时间
    if ((flags & DX_PREFETCH_MASK_V2_XBLK) == DX_PREFETCH_MASK_V2_XBLK && isNoSplit && !isFullLoad) {
        bool sameWeight = (nCnt == 1);
        if (!sameWeight) {
            uint8_t loopDirect;
            if (runInfo_.kernel_d > 1 || runInfo_.kernel_h > 1 || mCnt > nCnt) {
                loopDirect = 0; // n 为内层
            } else {
                loopDirect = 1; // LOOP_DNM
            }
            if (loopDirect == 1 && calRound >= XBLK_MIN_BLOCKS_PER_CORE && usedCoreNum > 0) {
                const uint64_t dinCnt = Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d),
                                                           tilingData_.get_singleCoreDin());
                const uint64_t mnCnt = mCnt * nCnt;
                const uint64_t depthMNCnt = dinCnt * mnCnt;
                uint64_t prevN = static_cast<uint64_t>(-1);
                for (uint64_t j = 0; j < calRound; ++j) {
                    // 块索引按 batch 回绕 (CalBasicBlockIdx 先减去 batch * depthMNCnt)
                    const uint64_t idx = (j * usedCoreNum) % depthMNCnt;
                    const uint64_t n = (idx % mnCnt) / mCnt;
                    if (j > 0 && n == prevN) {
                        sameWeight = true;
                        break;
                    }
                    prevN = n;
                }
            }
        }
        const bool singleIter = tilingData_.get_singleCoreM() == tilingData_.get_baseM() &&
                                tilingData_.get_singleCoreCin() == tilingData_.get_baseN() &&
                                tilingData_.get_singleCoreDin() == 1;
        const uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
        if (kIter <= DX_B1_KEEP_MAX_WINDOW * tilingData_.get_stepKb() && runInfo_.kernel_d == 1 && kernelHW > 1 &&
            loadB2Condition_ == B2_TRANSPOSE_AND_REVERSE && singleIter && sameWeight) {
            flags |= DX_PREFETCH_BIT_B1_KEEP;
        }
    }
    OP_LOGD(context_->GetNodeName(),
            "enableDxPrefetch=0x%x (v2=%d xblk=%d keep=%d) kIter=%lu stepKb=%u calRound=%lu totalCnt=%lu nCnt=%lu "
            "cubeTimeUs=%lu",
            flags, (flags & DX_PREFETCH_BIT_V2) != 0, (flags & DX_PREFETCH_BIT_XBLK) != 0,
            (flags & DX_PREFETCH_BIT_B1_KEEP) != 0, kIter, tilingData_.get_stepKb(), calRound, totalCnt, nCnt,
            cubeTimeUs);
    return flags;
}

// ============================== 十二、调试打印 ==============================
void Conv3DBackpropInputV2BaseTiling::PrintTilingSummary()
{
    PrintRunInfoData();
    PrintTilingRunInfo();
    PrintTilingData();
}

void Conv3DBackpropInputV2BaseTiling::PrintRunInfoData()
{
    std::stringstream ss;
    ss << "batch_n: " << runInfo_.batch_n << " groups: " << runInfo_.groups << " real_g: " << runInfo_.real_g
       << " dedx_cin: " << runInfo_.dedx_cin << " dedx_cin_g: " << runInfo_.dedx_cin_g
       << " dedx_cin1: " << runInfo_.dedx_cin1 << " dedx_cin1_g: " << runInfo_.dedx_cin1_g
       << " dedy_cout: " << runInfo_.dedy_cout << " dedy_cout_g: " << runInfo_.dedy_cout_g
       << " dedy_cout1: " << runInfo_.dedy_cout1 << " dedy_cout1_g: " << runInfo_.dedy_cout1_g
       << " dedx_d: " << runInfo_.dedx_d << " dedx_h: " << runInfo_.dedx_h << " dedx_w: " << runInfo_.dedx_w
       << " dedy_d: " << runInfo_.dedy_d << " dedy_h: " << runInfo_.dedy_h << " dedy_w: " << runInfo_.dedy_w
       << " kernel_d: " << runInfo_.kernel_d << " kernel_h: " << runInfo_.kernel_h << " kernel_w: " << runInfo_.kernel_w
       << " stride_d: " << runInfo_.stride_d << " stride_h: " << runInfo_.stride_h << " stride_w: " << runInfo_.stride_w
       << " pad_t: " << runInfo_.pad_t << " pad_h: " << runInfo_.pad_h << " pad_u:" << runInfo_.pad_u
       << " pad_d:" << runInfo_.pad_d << " pad_l:" << runInfo_.pad_l << " pad_r:" << runInfo_.pad_r
       << " backprop_pad_t:" << runInfo_.backprop_pad_t << " backprop_pad_h:" << runInfo_.backprop_pad_h
       << " backprop_pad_u:" << runInfo_.backprop_pad_u << " backprop_pad_d:" << runInfo_.backprop_pad_d
       << " backprop_pad_l:" << runInfo_.backprop_pad_l << " backprop_pad_r:" << runInfo_.backprop_pad_r
       << " dilation_d:" << runInfo_.dilation_d << " dilation_h:" << runInfo_.dilation_h
       << " dilation_w:" << runInfo_.dilation_w << " enlarge: " << runInfo_.enlarge
       << " hf32_flag: " << runInfo_.hf32_flag << " a_dtype_bytes:" << runInfo_.a_dtype_bytes
       << " b_dtype_bytes: " << runInfo_.b_dtype_bytes << " c_dtype_bytes: " << runInfo_.c_dtype_bytes
       << " initOutputFlag: " << runInfo_.initOutputFlag << " enRelu0: " << static_cast<uint32_t>(runInfo_.enRelu0)
       << " enRelu1: " << static_cast<uint32_t>(runInfo_.enRelu1)
       << " quantMode0: " << static_cast<uint32_t>(runInfo_.quantMode0)
       << " quantMode1: " << static_cast<uint32_t>(runInfo_.quantMode1)
       << " hasDualOutput: " << static_cast<uint32_t>(hasDualOutput_)
       << " offsetX: " << static_cast<int32_t>(runInfo_.offsetX)
       << " fixedShiftVal: " << static_cast<uint32_t>(runInfo_.fixedShiftVal)
       << " outBackpropFormat: " << static_cast<uint32_t>(runInfo_.outBackpropFormat)
       << " filterFormat: " << static_cast<uint32_t>(runInfo_.filterFormat)
       << " yFormat: " << static_cast<uint32_t>(runInfo_.yFormat)
       << " offsetX: " << static_cast<uint32_t>(runInfo_.offsetX)
       << " fixedShiftVal: " << static_cast<uint32_t>(runInfo_.fixedShiftVal);
    OP_LOGD(opName_, "runInfo Data: %s", ss.str().c_str());
}

void Conv3DBackpropInputV2BaseTiling::PrintTilingRunInfo()
{
    std::stringstream ss;
    ss << "enableC04Flag: " << tilingRunInfo_.enableC04Flag
       << " enableFullLoadTiling: " << tilingRunInfo_.enableFullLoadTiling
       << " enableVecTransFlag: " << tilingRunInfo_.enableVecTransFlag
       << " enableSplitKernelFlag: " << tilingRunInfo_.enableSplitKernelFlag
       << " tilingHkWkMode: " << static_cast<uint32_t>(tilingRunInfo_.tilingHkWkMode);
    OP_LOGD(opName_, "TilingRunInfo: %s", ss.str().c_str());
}

void Conv3DBackpropInputV2BaseTiling::PrintTilingData()
{
    optiling::Conv3DBackpropInputArch35TilingData& tiling = tilingData_;
    std::stringstream ss;
    // 删除shape stride dilation 相关打印 pads下移
    ss << " coreNum: " << tilingData_.get_coreNum() << " al0Pbuffer: " << static_cast<uint32_t>(tiling.get_al0Pbuffer())
       << " bl0Pbuffer: " << static_cast<uint32_t>(tiling.get_bl0Pbuffer())
       << " cl0Pbuffer: " << static_cast<uint32_t>(tiling.get_cl0Pbuffer())
       << " al1Pbuffer: " << static_cast<uint32_t>(tiling.get_al1Pbuffer())
       << " bl1Pbuffer: " << static_cast<uint32_t>(tiling.get_bl1Pbuffer())
       << " iterateOrder: " << static_cast<uint32_t>(tiling.get_iterateOrder())
       << " c0: " << static_cast<uint32_t>(tiling.get_c0())
       << " c0BitsA: " << static_cast<uint32_t>(tiling.get_c0BitsA())
       << " c0BitsB: " << static_cast<uint32_t>(tiling.get_c0BitsB())
       << " enlarge: " << static_cast<uint32_t>(tiling.get_enlarge())
       << " hf32Flag: " << static_cast<uint32_t>(tiling.get_hf32Flag())
       << " initOutputFlag: " << static_cast<uint32_t>(tiling.get_initOutputFlag())
       << " isBiasFullLoad: " << static_cast<uint32_t>(tiling.get_isBiasFullLoad()) << " cinG: " << tiling.get_cinG()
       << " coutG: " << tiling.get_coutG() << " cout1: " << tiling.get_cout1() << " cout1G: " << tiling.get_cout1G()
       << " group: " << tiling.get_group() << " oriGroup: " << tiling.get_oriGroup()
       << " backpropPadUp: " << tiling.get_backpropPadUp() << " backpropPadDown: " << tiling.get_backpropPadDown()
       << " backpropPadLeft: " << tiling.get_backpropPadLeft() << " backpropPadRight: " << tiling.get_backpropPadRight()
       << " singleCoreCout: " << tiling.get_singleCoreCout() << " singleCoreCin: " << tiling.get_singleCoreCin()
       << " singleCoreDin: " << tiling.get_singleCoreDin() << " baseM: " << tiling.get_baseM()
       << " baseK: " << tiling.get_baseK() << " baseN: " << tiling.get_baseN() << " stepKa: " << tiling.get_stepKa()
       << " stepKb: " << tiling.get_stepKb() << " singleIterateDk: " << tiling.get_singleIterateDk()
       << " singleCoreBatch: " << tiling.get_singleCoreBatch() << " singleCoreM: " << tiling.get_singleCoreM()
       << " enableVecTrans: " << static_cast<uint32_t>(tiling.get_enableVecTrans())
       << " kSCoutFullLoad: " << tiling.get_kSCoutFullLoad() << " kSUseWorkSpace: " << tiling.get_kSUseWorkSpace()
       << " enableFullLoad: " << static_cast<uint32_t>(tiling.get_enableFullLoad())
       << " enableSplitK: " << static_cast<uint32_t>(tiling.get_enableSplitK())
       << " useUbAccumForSplitK: " << static_cast<uint32_t>(tiling.get_useUbAccumForSplitK())
       << " kSegment: " << tiling.get_kSegment() << " kSegmentTail: " << tiling.get_kSegmentTail()
       << " kValueSegment: " << tiling.get_kValueSegment();
    OP_LOGD(opName_, "api tiling: %s", ss.str().c_str());
    PrintInputsAttrs(tiling);
}

bool Conv3DBackpropInputV2BaseTiling::PrintInputsAttrs(optiling::Conv3DBackpropInputArch35TilingData& tiling)
{
    const auto op_name = context_->GetNodeName();
    size_t weight_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 ||
                           opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                           opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) ?
                              TRANSPOSE_FILTER_INDEX :
                              FILTER_INDEX; // dx filter idx 1 | transpose filter idx 2
    size_t dedy_x_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 ||
                           opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                           opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) ?
                              TRANSPOSE_X_INDEX :
                              OUTPUT_BP_INDEX; // dx dedy idx 2 | transpose x idx 1
    auto inputSizeInfo = GetTensorInfo(context_, INPUT_SIZE_INDEX, true, kInputSizeDim); // input_size dim=1
    auto weightInfo = GetTensorInfo(context_, weight_index, true, kConv3DbpDim);
    auto dedyInfo = GetTensorInfo(context_, dedy_x_index, true, kConv3DbpDim);
    auto outputInfo = GetTensorInfo(context_, Y_INDEX, false, kConv3DbpDim);
    auto biasShape = context_->GetOptionalInputShape(BIAS_INDEX);
    TensorInfo biasInfo;
    if (biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0) {
        biasInfo = GetTensorInfo(context_, BIAS_INDEX, true, 1);
    }
    OP_LOGD(
        op_name,
        "input_size shape: %s, format: %s, dtype: %s; filter shape: %s, format: %s, dtype: %s; out_backprop/x shape: "
        "%s, format: %s, dtype: %s; y shape: %s, format: %s, dtype: %s; bias shape: %s, format: %s, dtype: %s;",
        DebugString(inputSizeInfo.shape).c_str(), ge::TypeUtils::FormatToSerialString(inputSizeInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(inputSizeInfo.dtype).c_str(), DebugString(weightInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(weightInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(weightInfo.dtype).c_str(), DebugString(dedyInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(dedyInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(dedyInfo.dtype).c_str(), DebugString(outputInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(outputInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(outputInfo.dtype).c_str(), DebugString(biasInfo.shape).c_str(),
        ge::TypeUtils::FormatToSerialString(biasInfo.format).c_str(),
        ge::TypeUtils::DataTypeToSerialString(biasInfo.dtype).c_str());

    PrintOpAttrs(op_name, tiling);

    return true;
}

void Conv3DBackpropInputV2BaseTiling::PrintOpAttrs(const std::string& opName,
                                                   optiling::Conv3DBackpropInputArch35TilingData& tiling)
{
    auto stridesShape = GetAttrVector(context_, strideIndex, kConv3DbpDim, "strides");
    // pads打印需要修改，可能从padding获取
    std::vector<int64_t> padsShape{tiling.get_padFront(), tiling.get_padUp(), tiling.get_padLeft()};
    auto dilationsShape = GetAttrVector(context_, dilationIndex, kConv3DbpDim, "dilations");
    auto attrs = context_->GetAttrs();
    const auto groups = attrs->GetAttrPointer<int64_t>(groupIndex);
    size_t enable_hf32_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 ||
                                opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
                                opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) ?
                                   TRANSPOSE_ENABLE_HF32_INDEX :
                                   ENABLE_HF32_INDEX; // dx hf32 idx 5 | transpose hf32 idx 7
    const auto enableHf32 = attrs->GetAttrPointer<bool>(enable_hf32_index);
    OP_CHECK_IF(groups == nullptr, CUBE_INNER_ERR_REPORT(opName, "failed to get groups from context."), return);
    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) {
        auto output_paddingShape = GetAttrVector(context_, OUTPUT_PADDING_INDEX, kConv3DbpDim, "output_padding");
        const auto offset = attrs->GetAttrPointer<int64_t>(OFFSET_X_INDEX);
        OP_LOGD(
            opName,
            "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, enable_hf32: %d, output_padding: %s, offset_x: %ld",
            DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(),
            *groups, *enableHf32, DebugString(output_paddingShape).c_str(), *offset);
    } else if (opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
               opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        auto output_paddingShape = GetAttrVector(context_, OUTPUT_PADDING_INDEX, kConv3DbpDim, "output_padding");
        const auto offset = attrs->GetAttrPointer<int64_t>(OFFSET_X_INDEX);
        const auto fusion_mode = attrs->GetAttrPointer<int64_t>(K_FUSION_MODE_CONV3D_TRANSPOSE_IDX);
        const auto y_quant_mode = attrs->GetAttrPointer<int64_t>(K_Y_QUANT_MODE_CONV3D_TRANSPOSE_IDX);
        OP_LOGD(opName,
                "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, output_padding: %s, offset_x: %ld, "
                "fusion_mode: %s, y_quant_mode: %s",
                DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(),
                *groups, DebugString(output_paddingShape).c_str(), *offset, std::to_string(*fusion_mode).c_str(),
                std::to_string(*y_quant_mode).c_str());
    } else {
        OP_LOGD(opName, "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, enable_hf32: %d.",
                DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(),
                *groups, *enableHf32);
    }
}

} // namespace Conv
} // namespace NN
} // namespace Ops
