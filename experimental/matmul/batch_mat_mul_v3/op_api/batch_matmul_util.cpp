/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "batch_matmul_util.h"

#include <cstdint>
#include <cstdlib>
#include <utility>

#include "runtime/runtime/base.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "op_api/op_api_def_nn.h"
#include "matmul.h"
#include "batch_matmul.h"
#include "level0/fill.h"
#include "level0/mul.h"
#include "matmul_v2tov3.h"
#include "transpose_batch_mat_mul.h"
#include "aclnn_kernels/transdata.h"
#include "cube_util.h"
#include "matmul_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "base/err_msg.h"
#include <string>
#include <vector>
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "../op_host/math_util_nn.h"
#include "fused_mat_mul.h"
#include "op_common/op_host/util/op_const_def.h"

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;

using namespace Ops::NN;
using namespace op;

namespace {
static const int32_t PENULTIMATE_DIM = 2;
static const int32_t LAST_DIM = 1;
static const uint64_t NUM_TWO = 2UL;
static const uint64_t NUM_THREE = 3UL;
static const int64_t BLOCK_BYTE_SIZE = 32L;
static const uint64_t BLOCK_SIZE_256 = 256UL;
static const uint64_t BLOCK_CUBE = 16UL;
static const uint64_t KB_SIZE = 1024UL;
static const uint64_t UB_SIZE = 248UL * 1024UL;
static const uint64_t MIN_BATCH_NUM = 128UL;
static const uint64_t MIN_BATCH_L0 = 4;
static const uint32_t SOC_SPEC_INFO_LEN = 32;
static constexpr int64_t FUSED_MATMUL_INNER_PRECISE_HIGH_PERFORMANCE = 1L;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_WEIGHTNZ = {op::DataType::DT_FLOAT16,
                                                                                op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_WITHOUT_BF16 = {op::DataType::DT_FLOAT,
                                                                                    op::DataType::DT_FLOAT16};
static const std::initializer_list<op::DataType> DTYPE_LIST_HALF = {op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static inline bool CheckNpuArchIsSupportBf16(void)
{
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    return (npuArch == NpuArch::DAV_2201) || IsNpuArch3510Series();
}

static const aclTensor* ProcessEmptyTensor(const aclTensor* self, const aclTensor* mat2, aclOpExecutor* executor)
{
    // 获取shape信息：batch 维允许单侧为 1 广播，结果 batch = max(self[0], mat2[0])
    op::Shape bmmEmptyShape = {std::max((self->GetViewShape())[0], (mat2->GetViewShape())[0]),
                               (self->GetViewShape())[1], (mat2->GetViewShape())[2]};
    auto output = executor->AllocTensor(bmmEmptyShape, self->GetDataType());
    OP_CHECK_NULL(output, return nullptr);
    if (output->IsEmpty()) {
        OP_LOGI("Returning an empty tensor without actually doing calculation.");
        return output;
    }
    FVector<int64_t> fillShape = GetShape(output);
    const aclTensor* dims = executor->ConvertToTensor(fillShape.data(), fillShape.size(), op::DataType::DT_INT64);
    aclIntArray* shapeArray = executor->AllocIntArray(fillShape.data(), fillShape.size());
    const aclScalar* valueScalar = executor->AllocScalar(0);
    const aclTensor* valueTensor = executor->ConvertToTensor(valueScalar, self->GetDataType());
    auto fillTensor = l0op::Fill(dims, valueTensor, shapeArray, executor);
    return fillTensor;
}

static const aclTensor* SetTensorToNDFormat(const aclTensor* input)
{
    OP_LOGD("set tensor to ND format.");
    auto formatTensor = const_cast<aclTensor*>(input);
    if (input->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ &&
        input->GetStorageFormat() != op::Format::FORMAT_ND) {
        formatTensor->SetViewFormat(op::Format::FORMAT_ND);
        formatTensor->SetOriginalFormat(op::Format::FORMAT_ND);
        formatTensor->SetStorageFormat(op::Format::FORMAT_ND);
    }
    return formatTensor;
}

static aclnnStatus SetBatchMatMulOpSupportInfoV2(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                                 const aclTensor* out, MmOpInfo& matmulOpInfo, int8_t cubeMathType)
{
    // 判断传入L0接口，用于计算的Dtype
    std::shared_ptr<NpuArchMatMulRuleBase> archRule = BuildRule();
    CHECK_RET(archRule != nullptr, ACLNN_ERR_PARAM_INVALID);

    aclnnStatus status = archRule->PromoteDtype(self, mat2, bias, out, cubeMathType, matmulOpInfo);
    CHECK_RET(status == ACLNN_SUCCESS, status);

    // 支持BF16的架构ACLNN中BMM全部走ND格式，其他架构进入函数路由
    if (CheckNpuArchIsSupportBf16()) {
        matmulOpInfo.support_info.output_format = Format::FORMAT_ND;
        matmulOpInfo.support_info.self_format = Format::FORMAT_ND;
        if (matmulOpInfo.ori_info.mat2_format == Format::FORMAT_FRACTAL_NZ) {
            matmulOpInfo.support_info.mat2_format = Format::FORMAT_FRACTAL_NZ;
        } else {
            matmulOpInfo.support_info.mat2_format = Format::FORMAT_ND;
        }
    } else {
        SetMmSupportFormat(self, mat2, matmulOpInfo);
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CreateBatchMatmulOpInfo(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                           const aclTensor* out, MmOpInfo& matmulOpInfo, int8_t cubeMathType,
                                           bool isBaddbmm)
{
    matmulOpInfo.ori_info.self_dtype = self->GetDataType();
    matmulOpInfo.ori_info.self_format = GetPrimaryFormat(self->GetStorageFormat());
    matmulOpInfo.ori_info.mat2_dtype = mat2->GetDataType();
    matmulOpInfo.ori_info.mat2_format = GetPrimaryFormat(mat2->GetStorageFormat());
    matmulOpInfo.ori_info.output_dtype = out->GetDataType();
    matmulOpInfo.ori_info.output_format = GetPrimaryFormat(out->GetStorageFormat());

    matmulOpInfo.support_info = matmulOpInfo.ori_info;

    SetBatchMatMulOpSupportInfoV2(self, mat2, bias, out, matmulOpInfo, cubeMathType);
    bool inputFp32Flag = matmulOpInfo.support_info.self_dtype == DataType::DT_FLOAT &&
                         matmulOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT;
    // 如果允许降精度处理， 则开启HF32模式（0x40），否则采用默认模式; 后续此字段配置需要按照字段表进行配置
    matmulOpInfo.opImplModeEnum = inputFp32Flag &&
                                          ((cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32)) ?
                                      0x40 :
                                      0x1;
    matmulOpInfo.enableHf32 = inputFp32Flag &&
                              ((cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32));

    bool inputFp16Flag = matmulOpInfo.support_info.self_dtype == DataType::DT_FLOAT16 &&
                         matmulOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT16;
    bool inputBf16Flag = matmulOpInfo.support_info.self_dtype == DataType::DT_BF16 &&
                         matmulOpInfo.support_info.mat2_dtype == DataType::DT_BF16;
    // 在A2/A3平台下，来自Baddbmm的接口调用，如果输入数据类型为fp16或bf16，且进行高精度计算，则使能输出数据类型为fp32
    matmulOpInfo.enableFp16Bf16InFp32Out = (inputFp16Flag || inputBf16Flag) &&
                                           (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201) &&
                                           (cubeMathType == KEEP_DTYPE) && isBaddbmm;

    OP_LOGD("opImplModeEnum=%ld, enableHf32=%d, cubeMathType=%d, enableFp16Bf16InFp32Out=%d",
            matmulOpInfo.opImplModeEnum, matmulOpInfo.enableHf32, cubeMathType, matmulOpInfo.enableFp16Bf16InFp32Out);

    GetMmInfo(matmulOpInfo);
    return ACLNN_SUCCESS;
}

static inline FVector<int64_t> GetBatchDim(const aclTensor* inputTensor)
{
    size_t tensorDim = inputTensor->GetViewShape().GetDimNum();
    auto dimFromEnd = [inputTensor, tensorDim](size_t fromEnd) -> int64_t {
        return tensorDim >= fromEnd ? inputTensor->GetViewShape().GetDim(tensorDim - fromEnd) : 1;
    };
    // Outermost to closest-to-M: rank-8 .. rank-3. Missing axes pad 1.
    FVector<int64_t> batchDim = {dimFromEnd(8), dimFromEnd(7), dimFromEnd(6),
                                 dimFromEnd(5), dimFromEnd(4), dimFromEnd(3)};
    return batchDim;
}

inline static bool IsBatchEqual(const FVector<int64_t>& batchDimForX1, const FVector<int64_t>& batchDimForX2)
{
    const size_t dimNumA = batchDimForX1.size();
    const size_t dimNumB = batchDimForX2.size();
    if (dimNumA != dimNumB) {
        return false;
    }
    for (size_t i = 0; i < dimNumA; i++) {
        if (batchDimForX1[i] != batchDimForX2[i]) {
            return false;
        }
    }
    return true;
}

inline static uint64_t GetBatchDimAll(const aclTensor* x)
{
    const FVector<int64_t> batchDims = GetBatchDim(x);
    int64_t result = 1L;
    for (int64_t d : batchDims) {
        result *= d;
    }
    return static_cast<uint64_t>(result);
};

static bool CheckAscendCScenario(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                 const MmOpInfo& mmOpInfo, const bool adjX1, const bool adjX2)
{
    if (mmOpInfo.support_info.self_format == ge::FORMAT_ND && mmOpInfo.support_info.mat2_format != ge::FORMAT_ND) {
        OP_LOGI("Hit batch_mat_mul_v3 weightNz.");
        return true;
    }
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    if (IsNpuArch3510Series()) {
        return true;
    }
    if ((npuArch != NpuArch::DAV_2201) || mmOpInfo.support_info.self_format != ge::FORMAT_ND ||
        mmOpInfo.support_info.mat2_format != ge::FORMAT_ND) {
        OP_LOGI("Not batch_mat_mul_v3 case for unsupported npu arch or unsupported Format.");
        return false;
    }
    if ((x1->GetDataType() != DataType::DT_FLOAT16 && x1->GetDataType() != DataType::DT_BF16 &&
         x1->GetDataType() != DataType::DT_FLOAT) ||
        (x2->GetDataType() != DataType::DT_FLOAT16 && x2->GetDataType() != DataType::DT_BF16 &&
         x2->GetDataType() != DataType::DT_FLOAT)) {
        OP_LOGI("Not batch_mat_mul_v3 case due to unsupported dtype.");
        return false;
    }
    if (bias != nullptr) {
        OP_LOGI("Batch_mat_mul_v3 case does not support bias yet.");
        return false;
    }

    size_t x1DimNum = x1->GetViewShape().GetDimNum();
    size_t x2DimNum = x2->GetViewShape().GetDimNum();
    constexpr size_t MAX_BATCH_DIM_NUM = 6; // rank>6（即 7/8 维）走 batch_mat_mul_v3 路径
    if (x1DimNum > MAX_BATCH_DIM_NUM || x2DimNum > MAX_BATCH_DIM_NUM) {
        OP_LOGI("Hit batch_mat_mul_v3 for rank 7/8.");
        return true;
    }

    // vector kernel scenario: effective N dim of x2 is 1
    // 当nDim = 1时，触发vector kernel场景
    int64_t nDim = x2->GetViewShape().GetDim(x2DimNum - 2);
    int64_t mDim = x1->GetViewShape().GetDim(x1DimNum - 2);
    int64_t kDim = x1->GetViewShape().GetDim(x1DimNum - 1);
    int64_t MAX_MK_DIM = 8;
    if (npuArch == NpuArch::DAV_2201 && adjX1 == 0 && adjX2 == 1 && nDim == 1 && mDim <= MAX_MK_DIM &&
        kDim <= MAX_MK_DIM) {
        OP_LOGI("Hit batch_mat_mul_v3 vector kernel scenario: effective N dimension is 1.");
        return true;
    }

    return Ops::NN::BmmCheckHitV3Shape(x1, x2, bias, adjX1, adjX2, mmOpInfo.support_info.self_format,
                                       mmOpInfo.support_info.mat2_format, mmOpInfo.enableFp16Bf16InFp32Out);
}

const aclIntArray* GetOutputSize(const aclTensor* x1, const aclTensor* x2, const bool adjX1, const bool adjX2,
                                 aclOpExecutor* executor)
{
    constexpr size_t maxDim = 8;
    constexpr size_t minDim = 2;
    constexpr size_t maxBatchDim = 6;
    size_t x1DimSize = x1->GetViewShape().GetDimNum();
    size_t x2DimSize = x2->GetViewShape().GetDimNum();
    if ((x1DimSize < minDim || x1DimSize > maxDim) || (x2DimSize < minDim || x2DimSize > maxDim)) {
        const std::string message = "BatchMatMul requires each input tensor to have 2 to 8 dimensions (the supported "
                                    "upper bound depends on "
                                    "the product: 8 on most products, 6 on other products), but x1 has " +
                                    std::to_string(x1DimSize) + " and x2 has " + std::to_string(x2DimSize) +
                                    ". Adjust the input tensor shapes to the supported dimension range.";
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "%s", message.c_str());
        const std::vector<const char*> msgKey = {"message"};
        const std::vector<const char*> msgValue = {message.c_str()};
        REPORT_PREDEFINED_ERR_MSG("EZ1001", msgKey, msgValue);
        return nullptr;
    }
    size_t outDimSize = std::max(x1DimSize, x2DimSize);
    int64_t outM = adjX1 ? x1->GetViewShape().GetDim(x1DimSize - 1) : x1->GetViewShape().GetDim(x1DimSize - 2);
    int64_t outN = adjX2 ? x2->GetViewShape().GetDim(x2DimSize - 2) : x2->GetViewShape().GetDim(x2DimSize - 1);
    FVector<int64_t> batchDimForX1 = GetBatchDim(x1);
    FVector<int64_t> batchDimForX2 = GetBatchDim(x2);

    std::vector<int64_t> outShape;
    for (size_t i = maxDim - outDimSize; i < maxBatchDim; i++) { // outDimSize is 2~8, i is 0~5
        outShape.emplace_back(std::max(batchDimForX1[i], batchDimForX2[i]));
    }
    outShape.emplace_back(outM);
    outShape.emplace_back(outN);
    return executor->AllocIntArray(outShape.data(), outShape.size());
}

const aclTensor* TransBmm2Mm(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, int64_t opImplModeEnum,
                             bool adjX1, bool adjX2, const bool offsetX, bool enableFp32Output, aclOpExecutor* executor)
{
    OP_LOGI("Hit bmm2mm scenario.");
    auto x1Bmm2Mm = l0op::Reshape(x1, {-1, x1->GetViewShape().GetDim(x1->GetViewShape().GetDimNum() - 1)}, executor);
    auto x2Bmm2Mm = l0op::Reshape(x2, {-1, x2->GetViewShape().GetDim(x2->GetViewShape().GetDimNum() - 1)}, executor);
    auto x2StorageShape = x2->GetStorageShape();
    if (x2->GetStorageFormat() == ge::FORMAT_FRACTAL_NZ) {
        x2Bmm2Mm->SetStorageShape(x2StorageShape);
        x2Bmm2Mm = l0op::ReFormat(x2Bmm2Mm, op::Format::FORMAT_FRACTAL_NZ);
    }
    const aclTensor* mmOut = nullptr;
    if (enableFp32Output) {
        OP_LOGI("Hit bmm2mm fp16/bf16 in - fp32 out scenario.");
        mmOut = l0op::MatMulV3NdFp162Fp32(x1Bmm2Mm, x2Bmm2Mm, bias, adjX1, adjX2, offsetX, opImplModeEnum, executor);
    } else {
        mmOut = l0op::MatMulV3Nd(x1Bmm2Mm, x2Bmm2Mm, bias, adjX1, adjX2, offsetX, opImplModeEnum, executor);
    }
    CHECK_RET(mmOut != nullptr, nullptr);
    auto outShapeIntArray = GetOutputSize(x1, x2, adjX1, adjX2, executor);
    CHECK_RET(outShapeIntArray != nullptr, nullptr);
    return l0op::Reshape(mmOut, outShapeIntArray, executor);
}

bool CheckArchIfBatchMatMulToMulDav2201(const aclTensor* self, const aclTensor* mat2, bool adjX1, bool adjX2)
{
    (void)adjX1;
    if (self->GetDataType() == DataType::DT_BF16 || mat2->GetDataType() == DataType::DT_BF16) {
        return checkBF16SizeValid(mat2, adjX2);
    }
    return true;
}

bool CheckShapeEqualToMul(const uint64_t& mDim, const uint64_t& nDim, const uint64_t& batchNum,
                          const uint64_t& dataSize, const uint64_t& alignNum)
{
    // 判断batch数是否符合条件(大于等于128)
    if (batchNum < MIN_BATCH_NUM) {
        return false;
    }
    if (nDim > BLOCK_BYTE_SIZE / dataSize && nDim <= BLOCK_SIZE_256 / dataSize) {
        return false;
    }
    if (nDim == 1) {
        return false;
    }
    uint64_t alignM = CeilAlign(mDim, alignNum);
    uint64_t alignN = CeilAlign(nDim, alignNum);
    if ((alignM + alignN + alignM * alignN) * dataSize > UB_SIZE) {
        return false;
    }
    // 判断n是否256B对齐
    return nDim % (BLOCK_SIZE_256 / dataSize) != 0;
}

bool CheckArchIfBatchMatMulToMulDav3510(const aclTensor* self, const aclTensor* mat2, bool adjX1, bool adjX2)
{
    // now only basic api iterbatch temp not need convert to mul
    uint64_t aicoreNum = static_cast<uint64_t>(GetCurrentPlatformInfo().GetCubeCoreNum());
    uint64_t dtypeSize = static_cast<uint64_t>(op::TypeSize(self->GetDataType()));
    uint64_t c0 = static_cast<uint64_t>(BLOCK_BYTE_SIZE) / dtypeSize;
    constexpr uint64_t floatSize = 4UL;
    constexpr uint64_t pingPong = 2UL;
    char val[SOC_SPEC_INFO_LEN];
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_a_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0aSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_b_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0bSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_c_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0cSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l1_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l1Size = std::strtoul(val, nullptr, 10);

    uint64_t mDim = adjX1 ? self->GetViewShape()[self->GetViewShape().GetDimNum() - 1] :
                            self->GetViewShape()[self->GetViewShape().GetDimNum() - NUM_TWO];
    uint64_t kDim = adjX1 ? self->GetViewShape()[self->GetViewShape().GetDimNum() - NUM_TWO] :
                            self->GetViewShape()[self->GetViewShape().GetDimNum() - 1];
    uint64_t nDim = adjX2 ? mat2->GetViewShape()[mat2->GetViewShape().GetDimNum() - NUM_TWO] :
                            mat2->GetViewShape()[mat2->GetViewShape().GetDimNum() - 1];
    uint64_t batchNum = GetBatchDimAll(self);
    bool batchEqual = IsBatchEqual(GetBatchDim(self), GetBatchDim(mat2));
    bool batchLargerThanAicNum = batchNum > aicoreNum;
    uint64_t alignMValue = CeilAlign(mDim, BLOCK_CUBE);
    uint64_t alignKaValue = adjX1 ? CeilAlign(kDim, BLOCK_CUBE) : CeilAlign(kDim, c0);
    uint64_t alignKbValue = adjX2 ? CeilAlign(kDim, c0) : CeilAlign(kDim, BLOCK_CUBE);
    uint64_t alignNValue = CeilAlign(nDim, BLOCK_CUBE);
    bool lessThanL0a = (alignMValue * alignKaValue * dtypeSize * pingPong <= l0aSize);
    bool lessThanL0b = (alignKbValue * alignNValue * dtypeSize * pingPong <= l0bSize);
    bool lessThanL0c = (alignMValue * alignNValue * floatSize * pingPong <= l0cSize);
    bool lessThanL1 = (alignMValue * alignKaValue + alignKbValue * alignNValue) * dtypeSize * pingPong <= l1Size;
    OP_LOGI("Checking If IterBatch Template in this npu arch: %ld.",
            static_cast<int64_t>(batchEqual && batchLargerThanAicNum && lessThanL0a && lessThanL0b && lessThanL0c &&
                                 lessThanL1));
    bool fitIterBatch = batchEqual && batchLargerThanAicNum && lessThanL0a && lessThanL0b && lessThanL0c && lessThanL1;
    bool fitBatchMatMulToMul = CheckShapeEqualToMul(mDim, nDim, batchNum, dtypeSize, c0);
    return !(fitIterBatch || fitBatchMatMulToMul);
}

using CheckArchIfBatchMatMulToMulFunc = bool (*)(const aclTensor* self, const aclTensor* mat2, bool adjX1, bool adjX2);
const static std::map<NpuArch, CheckArchIfBatchMatMulToMulFunc> CheckArchIfBatchMatMulToMulFuncMap = {
    {Ops::Base::DAV_3510, CheckArchIfBatchMatMulToMulDav3510},
    {NpuArch::DAV_2201, CheckArchIfBatchMatMulToMulDav2201},
};

const aclTensor* GetBatchMatmulOp(const aclTensor* selfTransdata, const aclTensor* mat2Transdata, const aclTensor* bias,
                                  const MmOpInfo& matmulOpInfo, bool adjX1, bool adjX2, const bool offsetX,
                                  aclOpExecutor* executor, bool isBaddbmm)
{
    auto bmmOpOut = selfTransdata;
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    bool enable16In32Out = NeedEnableFp32Output(matmulOpInfo.support_info.self_dtype,
                                                matmulOpInfo.support_info.mat2_dtype,
                                                matmulOpInfo.support_info.output_dtype, KEEP_DTYPE, bias);
    bool isNdNd = matmulOpInfo.support_info.self_format == ge::FORMAT_ND &&
                  matmulOpInfo.support_info.mat2_format == ge::FORMAT_ND;
    bool bmm16In32OutRorA2 = npuArch == NpuArch::DAV_2201 && enable16In32Out && isNdNd;
    bool enable2201Baddbmm16In32Out = (matmulOpInfo.support_info.self_dtype == op::DataType::DT_FLOAT16 ||
                                       matmulOpInfo.support_info.self_dtype == op::DataType::DT_BF16) &&
                                      isBaddbmm && (npuArch == NpuArch::DAV_2201);
    if (CheckAscendCScenario(selfTransdata, mat2Transdata, bias, matmulOpInfo, adjX1, adjX2) || bmm16In32OutRorA2) {
        if (IsNpuArch3510Series() && // 1.多维*2维(左非转置)2.多维*多维batch为1
            (GetBatchDimAll(mat2Transdata) <= 1 && (!adjX1 || GetBatchDimAll(selfTransdata) <= 1))) {
            int64_t opImplModeEnumV3 = matmulOpInfo.enableHf32 ? 0x40 :
                                                                 (matmulOpInfo.enableForceGrpAccForFp32 ? 0x4 : 0x1);
            return TransBmm2Mm(selfTransdata, mat2Transdata, bias, opImplModeEnumV3, adjX1, adjX2, offsetX,
                               enable16In32Out, executor);
        }
        OP_LOGI("Hit batch_mat_mul_v3 scenario.");
        if (enable16In32Out || enable2201Baddbmm16In32Out) {
            OP_LOGI("Hit batch_mat_mul_v3 fp16/bf16 in - fp32 out scenario.");
            bmmOpOut = l0op::BatchMatMulV3NdFp16Bf162Fp32(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2,
                                                          offsetX, matmulOpInfo.enableHf32, executor);
        } else {
            OP_LOGI("Hit BatchMatMulV3Nd scenario.");
            bmmOpOut = l0op::BatchMatMulV3Nd(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2, offsetX,
                                             matmulOpInfo.enableHf32, executor);
        }
        return bmmOpOut;
    }
    // 输入是FP16的场景
    if (matmulOpInfo.support_info.self_dtype == op::DataType::DT_FLOAT16 ||
        matmulOpInfo.support_info.self_dtype == op::DataType::DT_BF16) {
        if (matmulOpInfo.support_info.output_dtype != op::DataType::DT_FLOAT) {
            // 输入是FP16, 输出是FP16的场景
            if (matmulOpInfo.support_info.self_format == op::Format::FORMAT_ND) {
                bmmOpOut = l0op::BatchMatMulNd(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2, offsetX,
                                               matmulOpInfo.opImplModeEnum, executor);
            } else {
                bmmOpOut = l0op::BatchMatMulNzFp162Fp16(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2,
                                                        offsetX, matmulOpInfo.opImplModeEnum, executor);
            }
        } else {
            // 输入是FP16, 输出是FP32的场景
            if (matmulOpInfo.support_info.self_format == op::Format::FORMAT_ND) {
                bmmOpOut = l0op::BatchMatMulNdFp162Fp32(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2,
                                                        offsetX, matmulOpInfo.opImplModeEnum, executor);
            } else {
                bmmOpOut = l0op::BatchMatMulNzFp162Fp32(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2,
                                                        offsetX, matmulOpInfo.opImplModeEnum, executor);
            }
        }
    } else {
        // 输入是FP32,输出是FP32/BF16的场景
        bmmOpOut = l0op::BatchMatMulNd(selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2, offsetX,
                                       matmulOpInfo.opImplModeEnum, executor);
    }
    return bmmOpOut;
}

bool CheckTransNonContiguousShapeSupport(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias)
{
    uint64_t aicoreNum = static_cast<uint64_t>(GetCurrentPlatformInfo().GetCubeCoreNum());
    if (bias || aicoreNum == 0) {
        return false;
    }
    uint64_t dtypeSize = static_cast<uint64_t>(op::TypeSize(self->GetDataType()));
    constexpr uint64_t floatSize = 4UL;
    constexpr uint64_t pingPong = 2UL;

    char val[SOC_SPEC_INFO_LEN];
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_a_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0aSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_b_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0bSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_c_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0cSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l1_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l1Size = std::strtoul(val, nullptr, 10);

    uint64_t mDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - NUM_TWO];
    uint64_t kDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - 1];
    uint64_t nDim = mat2->GetViewShape()[mat2->GetViewShape().GetDimNum() - 1]; // 非连续场景viewshape一定是bkn格式
    uint64_t batchNum = GetBatchDimAll(self);
    bool batchEqual = IsBatchEqual(GetBatchDim(self), GetBatchDim(mat2));
    bool batchLargerThanAicNum = batchNum > aicoreNum;
    uint64_t alignMValue = CeilAlign(mDim, BLOCK_CUBE);
    uint64_t alignKaValue = CeilAlign(kDim, BLOCK_CUBE);
    uint64_t alignKbValue = CeilAlign(kDim, BLOCK_CUBE);
    uint64_t alignNValue = CeilAlign(nDim, BLOCK_CUBE);
    bool lessThanL0a = (alignMValue * alignKaValue * dtypeSize * pingPong <= l0aSize);
    bool lessThanL0b = (alignKbValue * alignNValue * dtypeSize * pingPong <= l0bSize);
    bool lessThanL0c = (alignMValue * alignNValue * floatSize * pingPong <= l0cSize);
    bool lessThanL1 = (alignMValue * alignKaValue + alignKbValue * alignNValue) * dtypeSize * pingPong <= l1Size;
    if (!batchEqual || !batchLargerThanAicNum || !lessThanL1) {
        return false;
    }
    bool l0CanLoadBatch = lessThanL0a && lessThanL0b && lessThanL0c && lessThanL1;
    constexpr static double defaultBalanceOfBatch = 0.8;
    uint64_t iterBatchL1 = FloorDiv(l1Size / pingPong,
                                    (alignMValue * alignKaValue + alignKbValue * alignNValue) * dtypeSize);
    if (!l0CanLoadBatch) {
        // if l0 can not load multi part of batch, cal to avoid formulate unbalance issue.
        double avgIterBatch = static_cast<double>(batchNum) / static_cast<double>(aicoreNum);
        double actualMaxIterBatch = static_cast<double>(CeilDiv(CeilDiv(batchNum, iterBatchL1),
                                                                aicoreNum) *
                                                        iterBatchL1);  // calculate one of the core load max batch
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch; // calculate fb rate of batch
        if (balanceRateOfBatch < defaultBalanceOfBatch) {              // balance of batch lower than 0.8
            OP_LOGI("FormulateBalanceRate lower than 0.8, unable to enter in bmm iterbatch module.");
            return false;
        }
        uint64_t iterBatchL0CNoDB = FloorDiv(l0cSize, alignMValue * alignNValue * floatSize);
        if (iterBatchL0CNoDB < 1UL) {
            OP_LOGI("baseM/baseN should load multi times, skip iterbatch.");
            return false;
        }
    }
    return true;
}

bool CheckMergeBatchNonContiguousShapeSupport(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                              bool adjX1, bool adjX2, int8_t cubeMathType)
{
    uint64_t aicoreNum = static_cast<uint64_t>(GetCurrentPlatformInfo().GetCubeCoreNum());
    bool isHf32 = (cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32);
    if (bias || aicoreNum == 0 || (self->GetDataType() == op::DataType::DT_FLOAT && !isHf32)) {
        return false;
    }
    bool batchEqual = IsBatchEqual(GetBatchDim(self), GetBatchDim(mat2));
    if (!batchEqual) {
        return false;
    }
    uint64_t batchNum = GetBatchDimAll(self);
    if (batchNum < MIN_BATCH_L0 * aicoreNum) {
        return false;
    }
    uint64_t adtypeSize = static_cast<uint64_t>(op::TypeSize(self->GetDataType()));
    uint64_t bdtypeSize = static_cast<uint64_t>(op::TypeSize(mat2->GetDataType()));
    uint64_t c0 = static_cast<uint64_t>(BLOCK_BYTE_SIZE) / adtypeSize;
    uint64_t mDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - NUM_TWO];
    uint64_t kDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - 1];
    uint64_t nDim = mat2->GetViewShape()[mat2->GetViewShape().GetDimNum() - 1]; // 非连续场景viewshape一定是bkn格式
    uint64_t alignKaValue = CeilAlign(kDim, c0);
    uint64_t alignNValue = CeilAlign(nDim, BLOCK_CUBE);
    if (alignKaValue < 64UL || mDim > nDim) {
        return false;
    }
    uint64_t tempAlignM = CeilAlign(mDim * MIN_BATCH_L0, BLOCK_CUBE);
    if (adjX1 && mDim > 1) {
        tempAlignM = MIN_BATCH_L0 * CeilAlign(mDim, BLOCK_CUBE);
    }
    uint64_t tempAlignN = MIN_BATCH_L0 * alignNValue;
    uint64_t minBaseK = c0;
    if (adjX1 || !adjX2) {
        minBaseK = CeilAlign(minBaseK, BLOCK_CUBE);
    }
    constexpr uint64_t floatSize = 4UL;
    constexpr uint64_t pingPong = 2UL;
    char val[SOC_SPEC_INFO_LEN];
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_a_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0aSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_b_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0bSize = std::strtoul(val, nullptr, 10);
    CHECK_RET(rtGetSocSpec("AICoreSpec", "l0_c_size", val, SOC_SPEC_INFO_LEN) == 0, false);
    uint64_t l0cSize = std::strtoul(val, nullptr, 10);
    uint64_t al0Size = tempAlignM * minBaseK * adtypeSize * pingPong;
    uint64_t bl0Size = tempAlignN * minBaseK * bdtypeSize * pingPong;
    if (al0Size > l0aSize || bl0Size > l0bSize || tempAlignM * tempAlignN * floatSize * pingPong > l0cSize) {
        return false;
    }
    return true;
}

bool CheckStreamKNonContiguousShapeSupport(const aclTensor* self, const aclTensor* mat2, int8_t cubeMathType)
{
    bool batchEqual = IsBatchEqual(GetBatchDim(self), GetBatchDim(mat2));
    if (!batchEqual) {
        return false;
    }
    uint64_t batchNum = GetBatchDimAll(self);
    uint64_t aicoreNum = static_cast<uint64_t>(GetCurrentPlatformInfo().GetCubeCoreNum());
    uint64_t aivNum = static_cast<uint64_t>(GetCurrentPlatformInfo().GetVectorCoreNum());
    if (aivNum != (aicoreNum * NUM_TWO)) {
        return false;
    }
    uint64_t adtypeSize = static_cast<uint64_t>(op::TypeSize(self->GetDataType()));
    constexpr uint64_t maxKThreshold = 2000000UL;
    constexpr uint64_t floatSize = 4UL;
    uint64_t mDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - NUM_TWO];
    uint64_t nDim = mat2->GetViewShape()[mat2->GetViewShape().GetDimNum() - 1]; // 非连续场景viewshape一定是bkn格式
    uint64_t kDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - 1];
    bool isHf32 = (cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32);
    // 如果dtype是fp32且k轴大于200万 则走基础模板来保证fp32的精度
    if (adtypeSize == floatSize && !isHf32 && kDim > maxKThreshold) {
        return false;
    }
    constexpr uint64_t kThreshold = 8192UL;
    if (CeilAlign(kDim, BLOCK_SIZE_256) < FloorDiv(std::max(kThreshold, aicoreNum * BLOCK_SIZE_256), adtypeSize)) {
        return false;
    }

    uint64_t alignValue = BLOCK_SIZE_256;
    if (adtypeSize == floatSize && !isHf32) {
        alignValue = BLOCK_BYTE_SIZE; // 如果是Fp32 基本块判断要用32
    }
    // 判断bmn是否需要已经能切16份及以上
    uint64_t mCnt = CeilDiv(mDim, alignValue);
    uint64_t nCnt = CeilDiv(nDim, alignValue);
    if (batchNum * mCnt * nCnt > aicoreNum / NUM_TWO) {
        return false;
    }
    return true;
}

NonContiguousMode CheckNonContiguousTranspose(const aclTensor* self, const aclTensor* mat2,
                                              bool& isANeedSwapInnerTwoDim, bool& isBNeedSwapInnerTwoDim,
                                              const aclTensor* bias, const aclTensor* out, bool adjX1, bool adjX2,
                                              int8_t cubeMathType)
{
    // NZ does not support the non-contiguous transpose passthrough.
    if (mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ ||
        self->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGI("Format NZ is not supported for transpose.");
        return NonContiguousMode::CONTINUOUS;
    }
    bool isATranspose = Ops::NN::IsTransposeNonContiguous(self, isANeedSwapInnerTwoDim);
    bool isBTranspose = Ops::NN::IsTransposeNonContiguous(mat2, isBNeedSwapInnerTwoDim);
    if (isATranspose && isBTranspose && (isANeedSwapInnerTwoDim || !isBNeedSwapInnerTwoDim)) {
        OP_LOGI("When isATranspose&isBTranspose, only support mbk * nbk");
        return NonContiguousMode::CONTINUOUS;
    }
    uint64_t kDim = self->GetViewShape()[self->GetViewShape().GetDimNum() - 1];
    if (!isBTranspose || kDim <= 1) {
        return NonContiguousMode::CONTINUOUS;
    }
    // 对shape校验，当前没有非连续场景支持streamk
    if (CheckStreamKNonContiguousShapeSupport(self, mat2, cubeMathType)) {
        OP_LOGI("Shape is not supported for transpose. It matches the streamk.");
        return NonContiguousMode::CONTINUOUS;
    }
    // transpose场景下，仅支持输入和输出dtype相同
    if (self->GetDataType() != mat2->GetDataType() || self->GetDataType() != out->GetDataType()) {
        OP_LOGI("The input and output data types must match for transpose.");
        return NonContiguousMode::CONTINUOUS;
    }
    // 对shape校验，当前没有非连续场景支持merge
    if (CheckMergeBatchNonContiguousShapeSupport(self, mat2, bias, adjX1, adjX2, cubeMathType)) {
        OP_LOGI("Shape is not supported for transpose. It matches the mergebatch.");
        return NonContiguousMode::CONTINUOUS;
    }
    // 对shape校验，A连续的场景，只支持多batch载入模板
    if (!isATranspose && !CheckTransNonContiguousShapeSupport(self, mat2, bias)) {
        OP_LOGI("Shape is not supported for transpose, self is contiguous but it does not match the iterbatch.");
        return NonContiguousMode::CONTINUOUS;
    }
    // A非连续场景仅支持基础模板
    if (isATranspose && CheckTransNonContiguousShapeSupport(self, mat2, bias)) {
        OP_LOGI("When isATranspose&isBTranspose, only basic template is supported.");
        return NonContiguousMode::CONTINUOUS;
    }
    if (isATranspose) {
        OP_LOGI("Hit isATranspose&isBTranspose transpose scenario.");
        return NonContiguousMode::AB_NON_CONTINUOUS;
    }
    OP_LOGI("Hit isBTranspose transpose scenario.");
    return NonContiguousMode::B_NON_CONTINUOUS;
}

bool CheckSocIfBatchMatMulToMulDefault(const aclTensor* self, const aclTensor* mat2, bool adjX1, bool adjX2)
{
    (void)self;
    (void)mat2;
    (void)adjX1;
    (void)adjX2;
    return false;
}

bool CheckArchIfBatchMatMulToMul(const aclTensor* self, const aclTensor* mat2, bool adjX1, bool adjX2)
{
    auto iter = (CheckArchIfBatchMatMulToMulFuncMap.find(op::GetCurrentPlatformInfo().GetCurNpuArch()) ==
                 CheckArchIfBatchMatMulToMulFuncMap.end()) ?
                    CheckSocIfBatchMatMulToMulDefault :
                    CheckArchIfBatchMatMulToMulFuncMap.at(op::GetCurrentPlatformInfo().GetCurNpuArch());
    return iter(self, mat2, adjX1, adjX2);
}

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* mat2, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(mat2, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias, const aclTensor* out,
                            int8_t cubeMathType)
{
    bool bf16flag = CheckNpuArchIsSupportBf16();
    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    auto dtypeList = bf16flag ? DTYPE_SUPPORT_LIST : DTYPE_SUPPORT_LIST_WITHOUT_BF16;
    OP_CHECK_DTYPE_NOT_SUPPORT(self, dtypeList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mat2, dtypeList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, dtypeList, return false);
    if (bias != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(bias, dtypeList, return false);
    }
    if (!bf16flag && (self->GetDataType() == op::DataType::DT_BF16 || mat2->GetDataType() == op::DataType::DT_BF16 ||
                      out->GetDataType() == op::DataType::DT_BF16)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Bfloat16 is unsupported by the current SOC version [%s], now self is %s, mat2 is %s, out is %s",
                op::ToString(socVersion).GetString(), op::ToString(self->GetDataType()).GetString(),
                op::ToString(mat2->GetDataType()).GetString(), op::ToString(out->GetDataType()).GetString());
        return false;
    }
    if (cubeMathType == KEEP_DTYPE && out->GetDataType() == op::DataType::DT_FLOAT16 &&
        self->GetDataType() == op::DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Input tensor's dtype[DT_FLOAT] should be the same as output's dtype[DT_FLOAT16].");
        return false;
    }
    if (cubeMathType == KEEP_DTYPE &&
        std::find(DTYPE_LIST_HALF.begin(), DTYPE_LIST_HALF.end(), self->GetDataType()) != DTYPE_LIST_HALF.end() &&
        std::find(DTYPE_LIST_HALF.begin(), DTYPE_LIST_HALF.end(), mat2->GetDataType()) != DTYPE_LIST_HALF.end()) {
        OP_CHECK_DTYPE_NOT_MATCH(self, mat2->GetDataType(), return false);
    }

    bool dtypeMatch = self->GetDataType() == mat2->GetDataType();
    if (!dtypeMatch) {
        OP_LOGW("Self's dtype [%s] and mat2's dtype [%s] are not equal. Promotion of Data Type will be applied",
                op::ToString(self->GetDataType()).GetString(), op::ToString(mat2->GetDataType()).GetString());
    }
    return true;
}

static inline bool CheckMathType(const aclTensor* self, const aclTensor* mat2, int8_t cubeMathType)
{
    bool selfFloat = self->GetDataType() == DataType::DT_FLOAT;
    bool mat2Float = mat2->GetDataType() == DataType::DT_FLOAT;
    auto promoteType = selfFloat || mat2Float ? DataType::DT_FLOAT : DataType::DT_FLOAT16;
    return CheckCubeMathTypeForMm(promoteType, cubeMathType);
}

static aclnnStatus SetBatchMatMulOpSupportInfo(const aclTensor* self, const aclTensor* mat2, MmOpInfo& matmulOpInfo,
                                               int8_t cubeMathType)
{
    // 判断传入L0接口，用于计算的Dtype
    SetMmSupportDType(matmulOpInfo, cubeMathType);

    // 2201/3510场景 ACLNN中BMM全部走ND格式，其他场景进入函数路由
    if (CheckNpuArchIsSupportBf16()) {
        matmulOpInfo.support_info.output_format = Format::FORMAT_ND;
        matmulOpInfo.support_info.self_format = Format::FORMAT_ND;
        if (matmulOpInfo.ori_info.mat2_format == Format::FORMAT_FRACTAL_NZ) {
            matmulOpInfo.support_info.mat2_format = Format::FORMAT_FRACTAL_NZ;
        } else {
            matmulOpInfo.support_info.mat2_format = Format::FORMAT_ND;
        }
    } else {
        SetMmSupportFormat(self, mat2, matmulOpInfo);
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus GetBatchMatmulOpInfo(const aclTensor* self, const aclTensor* mat2, const aclTensor* out,
                                        MmOpInfo& matmulOpInfo, int8_t cubeMathType, bool isBaddbmm)
{
    matmulOpInfo.ori_info.self_dtype = self->GetDataType();
    matmulOpInfo.ori_info.self_format = GetPrimaryFormat(self->GetStorageFormat());
    matmulOpInfo.ori_info.mat2_dtype = mat2->GetDataType();
    matmulOpInfo.ori_info.mat2_format = GetPrimaryFormat(mat2->GetStorageFormat());
    matmulOpInfo.ori_info.output_dtype = out->GetDataType();
    matmulOpInfo.ori_info.output_format = GetPrimaryFormat(out->GetStorageFormat());
    matmulOpInfo.support_info = matmulOpInfo.ori_info;

    SetBatchMatMulOpSupportInfo(self, mat2, matmulOpInfo, cubeMathType);
    bool inputFp32Flag = matmulOpInfo.support_info.self_dtype == DataType::DT_FLOAT &&
                         matmulOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT;
    // 如果允许降精度处理， 则开启HF32模式（0x40），否则采用默认模式; 后续此字段配置需要按照字段表进行配置
    matmulOpInfo.opImplModeEnum = inputFp32Flag &&
                                          ((cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32)) ?
                                      0x40 :
                                      0x1;
    matmulOpInfo.enableHf32 = inputFp32Flag &&
                              ((cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32));

    bool inputFp16Flag = matmulOpInfo.support_info.self_dtype == DataType::DT_FLOAT16 &&
                         matmulOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT16;
    bool inputBf16Flag = matmulOpInfo.support_info.self_dtype == DataType::DT_BF16 &&
                         matmulOpInfo.support_info.mat2_dtype == DataType::DT_BF16;
    // 在A2/A3平台下，来自Baddbmm的接口调用，如果输入数据类型为fp16或bf16，且进行高精度计算，则使能输出数据类型为fp32
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    matmulOpInfo.enableFp16Bf16InFp32Out = (inputFp16Flag || inputBf16Flag) && (npuArch == NpuArch::DAV_2201) &&
                                           (cubeMathType == KEEP_DTYPE) && isBaddbmm;
    OP_LOGD("opImplModeEnum=%ld, enableHf32=%d, cubeMathType=%d, enableFp16Bf16InFp32Out=%d",
            matmulOpInfo.opImplModeEnum, matmulOpInfo.enableHf32, cubeMathType, matmulOpInfo.enableFp16Bf16InFp32Out);
    GetMmInfo(matmulOpInfo);
    return ACLNN_SUCCESS;
}

bool CheckDtypeValidWeightNz(const aclTensor* self, const aclTensor* mat2, const aclTensor* out, int8_t cubeMathType)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if ((npuArch != NpuArch::DAV_2201) && !IsNpuArch3510Series()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batchmatmulweightnz is unsupported in this npu arch");
        return false;
    }
    bool enable16In32Out = NeedEnableFp32Output(self->GetDataType(), mat2->GetDataType(), out->GetDataType(),
                                                cubeMathType);
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mat2, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
    if (enable16In32Out) {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
    }
    if (self->GetDataType() != mat2->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self's dtype [%s] and mat2's dtype [%s] are not equal.",
                op::ToString(self->GetDataType()).GetString(), op::ToString(mat2->GetDataType()).GetString());
        return false;
    }

    if (out->GetDataType() != DataType::DT_FLOAT && self->GetDataType() != out->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self's dtype [%s] and out's dtype [%s] are not equal.",
                op::ToString(self->GetDataType()).GetString(), op::ToString(out->GetDataType()).GetString());
        return false;
    }
    return true;
}

static aclnnStatus CheckBmmOp(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias, const aclTensor* out,
                              int8_t cubeMathType)
{
    CHECK_RET(CheckNotNull(self, mat2, out), ACLNN_ERR_PARAM_NULLPTR);
    if (mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        CHECK_RET(CheckDtypeValidWeightNz(self, mat2, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);
    } else {
        CHECK_RET(CheckDtypeValid(self, mat2, bias, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);
    }
    CHECK_RET(CheckDtypeValid(self, mat2, bias, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckMathType(self, mat2, cubeMathType), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

bool IsPlainBatchFormat(op::Format format)
{
    return format == Format::FORMAT_ND || format == Format::FORMAT_NCL || format == Format::FORMAT_NCHW ||
           format == Format::FORMAT_NHWC || format == Format::FORMAT_NCDHW || format == Format::FORMAT_NDHWC;
}

bool IsAlignedBatchAxis(int64_t size) { return size >= 16 && size <= 128 && size % 16 == 0; }

bool CanPassBatchStride(const aclTensor* a, const aclTensor* b, const aclTensor* out, bool& transpose)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != Ops::Base::DAV_3510 ||
        a->GetDataType() != op::DataType::DT_FLOAT || a->GetDataType() != b->GetDataType() ||
        a->GetDataType() != out->GetDataType() || !IsPlainBatchFormat(a->GetStorageFormat()) ||
        !IsPlainBatchFormat(b->GetStorageFormat()) || !IsPlainBatchFormat(out->GetStorageFormat())) {
        return false;
    }
    const auto& x = a->GetViewShape();
    const auto& y = b->GetViewShape();
    const auto& strides = a->GetViewStrides();
    const size_t rank = x.GetDimNum();
    if ((rank != 3 && rank != 4) || y.GetDimNum() != rank || strides.size() != rank ||
        b->GetViewStrides().size() != rank || (rank == 4 && (x[0] != 1 || y[0] != 1)) || !op::IsContiguous(b)) {
        return false;
    }
    const int64_t batch = x[rank - 3];
    const int64_t m = x[rank - 2];
    const int64_t k = x[rank - 1];
    if (batch < 2 || batch > 65535 || y[rank - 3] != batch || y[rank - 2] != k || !IsAlignedBatchAxis(m) ||
        !IsAlignedBatchAxis(k) || !IsAlignedBatchAxis(y[rank - 1])) {
        return false;
    }
    transpose = strides[rank - 2] == 1 && strides[rank - 1] == m;
    if (!transpose && (strides[rank - 2] != k || strides[rank - 1] != 1)) {
        return false;
    }
    const int64_t pitch = strides[rank - 3];
    if (pitch <= m * k || pitch > UINT32_MAX) {
        return false;
    }
    const int64_t offset = a->GetViewOffset();
    const int64_t storage = a->GetStorageShape().GetShapeSize();
    const int64_t span = (batch - 1) * pitch + m * k;
    return offset >= 0 && storage >= span && offset <= storage - span;
}
} // namespace

namespace Ops {
namespace NN {
bool CanBatchMatMulToMul(const aclTensor* self, const aclTensor* mat2, const MmOpInfo& mmOpInfo, const aclTensor* bias,
                         bool adjX1, bool adjX2)
{
    return IfKEqual1(self, mmOpInfo, adjX1, bias) && CheckArchIfBatchMatMulToMul(self, mat2, adjX1, adjX2);
}

int64_t ProcessEqual1Cases(const aclTensor*& selfCast, const aclTensor*& mat2Cast, MmOpInfo& matmulOpInfo,
                           const aclTensor*& bias, bool& adjX1, bool& adjX2, const aclTensor*& selfReshape,
                           const aclTensor*& mat2Reshape, aclOpExecutor* executor, bool& ifKEqual1)
{
    ifKEqual1 = CanBatchMatMulToMul(selfCast, mat2Cast, matmulOpInfo, bias, adjX1, adjX2);
    selfReshape = selfCast;
    mat2Reshape = mat2Cast;
    auto ret = ifKEqual1 ? ProcessKEqual1(selfReshape, mat2Reshape, adjX1, adjX2, executor) :
                           ProcessMNEqual1(selfReshape, mat2Reshape, matmulOpInfo.support_info, adjX1, adjX2, executor);
    return ret == ACLNN_SUCCESS ? 0 : -1;
}

const aclTensor* ExecBatchMatmulOpWithBiasAndAttrs(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                                   const aclTensor* out, bool adjX1, bool adjX2, int8_t cubeMathType,
                                                   aclOpExecutor* executor, bool isBaddbmm)
{
    CHECK_RET(CheckMathType(self, mat2, cubeMathType), nullptr);
    MmOpInfo matmulOpInfo;
    GetBatchMatmulOpInfo(self, mat2, out, matmulOpInfo, cubeMathType, isBaddbmm);

    auto selfCast = l0op::Cast(self, matmulOpInfo.support_info.self_dtype, executor);
    CHECK_RET(selfCast != nullptr, nullptr);

    auto mat2Cast = l0op::Cast(mat2, matmulOpInfo.support_info.mat2_dtype, executor);
    CHECK_RET(mat2Cast != nullptr, nullptr);

    // k,m,n=1特殊场景
    auto selfReshape = selfCast;
    auto mat2Reshape = mat2Cast;

    bool ifKEqual1 = false;
    CHECK_RET(ProcessEqual1Cases(selfCast, mat2Cast, matmulOpInfo, bias, adjX1, adjX2, selfReshape, mat2Reshape,
                                 executor, ifKEqual1) != -1,
              nullptr);

    auto selfTransdata = l0op::TransData(selfReshape, matmulOpInfo.support_info.self_format, 0, executor);
    CHECK_RET(selfTransdata != nullptr, nullptr);
    auto mat2Transdata = l0op::TransData(mat2Reshape, matmulOpInfo.support_info.mat2_format, 0, executor);
    CHECK_RET(mat2Transdata != nullptr, nullptr);

    const aclTensor* bmmOpOut = nullptr;
    bool enable16In32Out = NeedEnableFp32Output(self->GetDataType(), mat2->GetDataType(), out->GetDataType(),
                                                cubeMathType, bias);
    auto selfCastfp32 = selfTransdata;
    auto mat2Castfp32 = mat2Transdata;
    if (ifKEqual1) {
        if (enable16In32Out) {
            // 16in32out场景下升精度处理
            selfCastfp32 = l0op::Cast(selfTransdata, op::DataType::DT_FLOAT, executor);
            CHECK_RET(selfCastfp32 != nullptr, nullptr);
            mat2Castfp32 = l0op::Cast(mat2Transdata, op::DataType::DT_FLOAT, executor);
            CHECK_RET(mat2Castfp32 != nullptr, nullptr);
        }
        OP_LOGI("K=1: use Mul for the matrix product.");
        bmmOpOut = l0op::Mul(selfCastfp32, mat2Castfp32, executor);
    } else {
        bmmOpOut = GetBatchMatmulOp(selfTransdata, mat2Transdata, bias, matmulOpInfo, adjX1, adjX2, 0, executor,
                                    isBaddbmm);
    }

    CHECK_RET(bmmOpOut != nullptr, nullptr);

    auto transdataOut = l0op::TransData(bmmOpOut, matmulOpInfo.ori_info.output_format, 0, executor);
    CHECK_RET(transdataOut != nullptr, nullptr);

    // 固定写法，将计算结果转换成输出out的数据类型
    auto castOut = l0op::Cast(transdataOut, out->GetDataType(), executor);
    CHECK_RET(castOut != nullptr, nullptr);

    return castOut;
}

const aclTensor* ExecBatchMatmulOp(const aclTensor* self, const aclTensor* mat2, const aclTensor* out, bool adjX1,
                                   bool adjX2, int8_t cubeMathType, aclOpExecutor* executor)
{
    return ExecBatchMatmulOpWithBiasAndAttrs(self, mat2, nullptr, out, adjX1, adjX2, cubeMathType, executor, false);
}

namespace {
// expand 广播输入（batch 维 stride=0）：所有 batch 共享同一份数据。把 stride=0 且 size>1 的
// batch 维折叠成 1，交给 batch matmul 的 batch 广播，避免 Contiguous 把逻辑上的 N 份物化（会 OOM）。
const aclTensor* CollapseExpandBroadcastBatch(const aclTensor* tensor, const aclTensor* other, const aclTensor* out,
                                              aclOpExecutor* executor)
{
    if (tensor == nullptr) {
        return nullptr;
    }
    const auto& shape = tensor->GetViewShape();
    const size_t dimNum = shape.GetDimNum();
    constexpr size_t MATRIX_DIM_COUNT = 2;
    if (dimNum <= MATRIX_DIM_COUNT || out == nullptr) {
        return tensor;
    }
    const auto& strides = tensor->GetViewStrides();
    const bool otherRankMatched = (other != nullptr) && (other->GetViewShape().GetDimNum() == dimNum);
    const bool outRankMatched = (out->GetViewShape().GetDimNum() == dimNum);
    // 只有对侧操作数在对应 batch 维提供完整长度（非 stride=0 广播）且与 out 的该维一致时才折叠，
    // 保证折叠后 max(两侧 batch) == out 的 batch 维，避免把输出 batch 退化成 1（不做功能性回归）。
    if (!otherRankMatched || !outRankMatched) {
        return tensor;
    }
    const auto& otherShape = other->GetViewShape();
    const auto& otherStrides = other->GetViewStrides();
    const auto& outShape = out->GetViewShape();
    op::Shape newShape = shape;
    bool changed = false;
    for (size_t i = 0; i + MATRIX_DIM_COUNT < dimNum; ++i) {
        if (strides[i] != 0 || shape.GetDim(i) <= 1) {
            continue;
        }
        const int64_t otherDim = otherShape.GetDim(i);
        if (otherStrides[i] == 0 || otherDim <= 1 || outShape.GetDim(i) != otherDim) {
            continue;
        }
        newShape.SetDim(i, 1);
        changed = true;
    }
    if (!changed) {
        return tensor;
    }
    OP_LOGI("bmm input has expand-broadcast batch dim (stride=0); collapse the broadcast side to 1 (other operand "
            "supplies the full batch, matching out) to avoid materialization.");
    // CreateView 先传 offset=0，再把真实 offset 及 format 字段写回描述符，保证 Contiguous
    // 只应用一次 offset；转置/slice 视图的切片基址由此保留。
    auto view = executor->CreateView(tensor, newShape, tensor->GetStorageShape(), strides, 0);
    CHECK_RET(view != nullptr, nullptr);
    view->SetViewOffset(tensor->GetViewOffset());
    view->SetViewFormat(tensor->GetViewFormat());
    view->SetStorageFormat(tensor->GetStorageFormat());
    view->SetOriginalFormat(tensor->GetOriginalFormat());
    return view;
}
} // namespace

const aclTensor* ExecBmmOpWithBias(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                   const aclTensor* out, int8_t cubeMathType, aclOpExecutor* executor, bool isBaddbmm)
{
    CHECK_RET(CheckBmmOp(self, mat2, bias, out, cubeMathType) == ACLNN_SUCCESS, nullptr);
    if (self->IsEmpty() || mat2->IsEmpty()) {
        auto emptyOut = ProcessEmptyTensor(self, mat2, executor);
        CHECK_RET(emptyOut != nullptr, nullptr);
        return emptyOut;
    }

    // 折叠 expand 广播的 batch 维（stride=0）：仅当对侧操作数提供完整 batch 且与 out 的 batch 一致时折叠，
    // 保证 max(两侧 batch) 不变；否则保持原 shape 走 Contiguous，避免输出 batch 退化。
    const aclTensor* selfCollapsed = CollapseExpandBroadcastBatch(self, mat2, out, executor);
    CHECK_RET(selfCollapsed != nullptr, nullptr);
    const aclTensor* mat2Collapsed = CollapseExpandBroadcastBatch(mat2, self, out, executor);
    CHECK_RET(mat2Collapsed != nullptr, nullptr);
    self = selfCollapsed;
    mat2 = mat2Collapsed;

    // reformat，全部转成ND
    auto reformatSelf = self;
    reformatSelf = l0op::ReFormat(self, op::Format::FORMAT_ND);
    CHECK_RET(reformatSelf != nullptr, nullptr);
    auto transposeSelf = Ops::NN::IsTransposeLastTwoDims(self);
    auto transposeMat2 = false;
    const aclTensor* reformatMat2 = nullptr;
    if (mat2->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGI("mat2 StorageFormat not FORMAT_FRACTAL_NZ.");
        reformatMat2 = l0op::ReFormat(mat2, op::Format::FORMAT_ND);
    } else {
        reformatMat2 = mat2;
    }
    auto reformatOut = l0op::ReFormat(out, op::Format::FORMAT_ND);
    CHECK_RET(reformatOut != nullptr, nullptr);

    auto contiguousSelf = reformatSelf;
    auto contiguousMat2 = reformatMat2;

    transposeSelf = Ops::NN::IsTransposeLastTwoDims(self);
    if (transposeSelf) {
        contiguousSelf = executor->CreateView(self, SwapLastTwoDimValue(self->GetViewShape()), self->GetViewOffset());
    } else {
        contiguousSelf = l0op::Contiguous(self, executor);
    }
    CHECK_RET(contiguousSelf != nullptr, nullptr);

    transposeMat2 = Ops::NN::IsTransposeLastTwoDims(mat2);
    if (transposeMat2) {
        contiguousMat2 = executor->CreateView(mat2, SwapLastTwoDimValue(mat2->GetViewShape()), mat2->GetViewOffset());
    } else {
        contiguousMat2 = l0op::Contiguous(mat2, executor);
    }
    CHECK_RET(contiguousMat2 != nullptr, nullptr);

    // weightnz storageshape刷新, 适配SwapLastTwoDimValue
    if (mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        contiguousMat2->SetStorageShape(mat2->GetStorageShape());
    }

    // bias非连续转连续以及转换dtype
    auto contiguousBias = bias;
    if (contiguousBias != nullptr) {
        contiguousBias = ContiguousBias(self, bias, executor);
        CHECK_RET(contiguousBias != nullptr, nullptr);
    }

    auto batchMatmulOut = ExecBatchMatmulOpWithBiasAndAttrs(contiguousSelf, contiguousMat2, contiguousBias, reformatOut,
                                                            transposeSelf, transposeMat2, cubeMathType, executor,
                                                            isBaddbmm);

    CHECK_RET(batchMatmulOut != nullptr, nullptr);

    // reformat成原来out的数据格式
    auto reformatBmmOut = l0op::ReFormat(batchMatmulOut, out->GetViewFormat());
    CHECK_RET(reformatBmmOut != nullptr, nullptr);

    return reformatBmmOut;
}

const aclTensor* ExecBmmOp(const aclTensor* self, const aclTensor* mat2, const aclTensor* out, int8_t cubeMathType,
                           aclOpExecutor* executor, bool isBaddbmm)
{
    return ExecBmmOpWithBias(self, mat2, nullptr, out, cubeMathType, executor, isBaddbmm);
}

// 同步重排view shape和stride，保留存储shape和offset。
static const aclTensor* CreateTBMMInputView(const aclTensor* tensor, const int64_t* order, aclOpExecutor* executor)
{
    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    op::Shape viewShape{shape.GetDim(order[0]), shape.GetDim(order[1]), shape.GetDim(order[2])};
    op::Strides viewStrides{strides[order[0]], strides[order[1]], strides[order[2]]};
    auto view = executor->CreateView(tensor, viewShape, tensor->GetStorageShape(), viewStrides,
                                     tensor->GetViewOffset());
    CHECK_RET(view != nullptr, nullptr);
    return SetTensorToNDFormat(view);
}

static const aclTensor* ExecBmmWithBatchStride(const aclTensor* a, const aclTensor* b, const aclTensor* out,
                                               bool transpose, aclOpExecutor* executor)
{
    // Keep the batch pitch and storage offset in rank-three ND views. Express the inner transpose as an attribute.
    const int64_t rank = a->GetViewShape().GetDimNum();
    int64_t order[3] = {rank - 3, rank - 2, rank - 1};
    const auto* bView = CreateTBMMInputView(b, order, executor);
    CHECK_RET(bView != nullptr, nullptr);
    if (transpose) {
        std::swap(order[1], order[2]);
    }
    const auto* aView = CreateTBMMInputView(a, order, executor);
    CHECK_RET(aView != nullptr, nullptr);

    // The caller has ruled out bias and HF32. Pass both FP32 views directly to preserve the batch pitch.
    auto result = l0op::BatchMatMulV3Nd(aView, bView, nullptr, nullptr, transpose, false, false, false, executor);
    CHECK_RET(result != nullptr, nullptr);
    if (out->GetViewShape().GetDimNum() == 4) {
        result = l0op::Reshape(result, out->GetViewShape(), executor);
        CHECK_RET(result != nullptr, nullptr);
    }
    return l0op::ReFormat(result, out->GetViewFormat());
}

static bool CanRouteNonContiguousToTBMM(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                        const aclTensor* out)
{
    const auto& aShape = self->GetViewShape();
    const auto& bShape = mat2->GetViewShape();
    const auto dtype = self->GetDataType();
    if (aShape.GetDimNum() != NUM_THREE || bShape.GetDimNum() != NUM_THREE || aShape.GetDim(0) != bShape.GetDim(0) ||
        dtype != mat2->GetDataType() || dtype != out->GetDataType() ||
        (dtype != DataType::DT_FLOAT16 && dtype != DataType::DT_BF16 && dtype != DataType::DT_FLOAT)) {
        return false;
    }
    if (bias == nullptr) {
        return true;
    }
    const auto& biasShape = bias->GetViewShape();
    const int64_t n = bShape.GetDim(2);
    return (biasShape.GetDimNum() == 1 && biasShape.GetDim(0) == n) ||
           (biasShape.GetDimNum() == 2 && biasShape.GetDim(0) == 1 && biasShape.GetDim(1) == n);
}

static const aclTensor* TryRouteNonContiguousToTBMM(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                                    const aclTensor* out, int8_t cubeMathType, aclOpExecutor* executor,
                                                    NonContiguousMode nonContiguousMode, bool transposeSelf,
                                                    bool isBNeedSwapInnerTwoDim, bool isBaddbmm)
{
    const bool isABNonContiguous = nonContiguousMode == NonContiguousMode::AB_NON_CONTINUOUS;
    // perm长度3对应三维张量；值0/1/2是视图轴下标，不是维度大小。
    // x1/x2/y分别按计算轴(B,M,K)/(B,K,N)/(B,M,N)记录各轴在视图中的位置。
    int64_t permX1List[3] = {0, 1, 2}; // BMK视图：B/M/K对应轴0/1/2。
    if (isABNonContiguous) {
        std::swap(permX1List[0], permX1List[1]); // [1,0,2]：MBK视图，B/M/K对应轴1/0/2。
    } else if (transposeSelf) {
        std::swap(permX1List[1], permX1List[2]); // [0,2,1]：BKM视图，B/M/K对应轴0/2/1。
    }
    const int64_t permX2NbkList[3] = {1, 2, 0}; // 连续(N,B,K)视图，B/K/N对应轴1/2/0。
    const int64_t permX2KbnList[3] = {1, 0, 2}; // KBN视图为(K,B,N)，B/K/N对应轴1/0/2。
    const auto* permX2List = isBNeedSwapInnerTwoDim ? permX2NbkList : permX2KbnList;
    const int64_t nbkViewOrder[3] = {2, 0, 1}; // 从逻辑BKN视图恢复物理NBK。
    const int64_t identityPerm[3] = {0, 1, 2}; // (B,M,N)输出。

    MmOpInfo matmulOpInfo;
    CHECK_RET(CreateBatchMatmulOpInfo(self, mat2, bias, out, matmulOpInfo, cubeMathType, isBaddbmm) == ACLNN_SUCCESS,
              nullptr);
    if (matmulOpInfo.support_info.self_dtype != self->GetDataType() ||
        matmulOpInfo.support_info.mat2_dtype != mat2->GetDataType() ||
        matmulOpInfo.support_info.output_dtype != out->GetDataType()) {
        return nullptr;
    }

    const auto* x1View = self;
    if (isABNonContiguous || transposeSelf) {
        x1View = CreateTBMMInputView(self, permX1List, executor);
    } else {
        const auto* x1Nd = l0op::ReFormat(self, op::Format::FORMAT_ND);
        CHECK_RET(x1Nd != nullptr, nullptr);
        x1View = l0op::Contiguous(x1Nd, executor);
    }
    CHECK_RET(x1View != nullptr, nullptr);
    const auto* x2View = CreateTBMMInputView(mat2, isBNeedSwapInnerTwoDim ? nbkViewOrder : permX2KbnList, executor);
    CHECK_RET(x2View != nullptr, nullptr);

    auto contiguousBias = bias;
    if (bias != nullptr) {
        CHECK_RET(ContiguousAndCastBias(bias, contiguousBias, matmulOpInfo.support_info.bias_dtype, executor), nullptr);
    }

    auto permX1 = executor->AllocIntArray(permX1List, NUM_THREE);
    auto permX2 = executor->AllocIntArray(permX2List, NUM_THREE);
    auto permY = executor->AllocIntArray(identityPerm, NUM_THREE);
    CHECK_RET(permX1 != nullptr && permX2 != nullptr && permY != nullptr, nullptr);
    auto tbmmOut = l0op::TransposeBatchMatMul(x1View, x2View, contiguousBias, nullptr, permX1, permX2, permY,
                                              matmulOpInfo.enableHf32, 1, executor);
    CHECK_RET(tbmmOut != nullptr, nullptr);
    auto result = l0op::ReFormat(tbmmOut, out->GetViewFormat());
    CHECK_RET(result != nullptr, nullptr);
    OP_LOGI("Non-contiguous batchmatmul routed to TransposeBatchMatMul tensor-api.");
    return result;
}

const aclTensor* ExecBmmOpWithBiasV2(const aclTensor* self, const aclTensor* mat2, const aclTensor* bias,
                                     const aclTensor* out, int8_t cubeMathType, aclOpExecutor* executor, bool isBaddbmm)
{
    if (self->IsEmpty() || mat2->IsEmpty()) {
        auto emptyOut = ProcessEmptyTensor(self, mat2, executor);
        CHECK_RET(emptyOut != nullptr, nullptr);
        return emptyOut;
    }

    // 折叠 expand 广播的 batch 维（stride=0）：仅当对侧操作数提供完整 batch 且与 out 的 batch 一致时折叠，
    // 保证 max(两侧 batch) 不变；否则保持原 shape 走 Contiguous，避免输出 batch 退化。
    const aclTensor* selfCollapsed = CollapseExpandBroadcastBatch(self, mat2, out, executor);
    CHECK_RET(selfCollapsed != nullptr, nullptr);
    const aclTensor* mat2Collapsed = CollapseExpandBroadcastBatch(mat2, self, out, executor);
    CHECK_RET(mat2Collapsed != nullptr, nullptr);
    self = selfCollapsed;
    mat2 = mat2Collapsed;

    bool transpose = false;
    if (bias == nullptr && !isBaddbmm && cubeMathType == KEEP_DTYPE && CanPassBatchStride(self, mat2, out, transpose)) {
        return ExecBmmWithBatchStride(self, mat2, out, transpose, executor);
    }

    auto transposeSelf = Ops::NN::IsTransposeLastTwoDims(self);
    auto transposeMat2 = Ops::NN::IsTransposeLastTwoDims(mat2);
    bool isANeedSwapInnerTwoDim = false; // 非连续场景下左矩阵转置属性
    bool isBNeedSwapInnerTwoDim = false; // 非连续场景下右矩阵转置属性
    const bool canRouteTbmm = IsNpuArch3510Series() && CanRouteNonContiguousToTBMM(self, mat2, bias, out);
    const auto nonContiguousMode = CheckNonContiguousTranspose(self, mat2, isANeedSwapInnerTwoDim,
                                                               isBNeedSwapInnerTwoDim, bias, out, transposeSelf,
                                                               transposeMat2, cubeMathType);
    if (canRouteTbmm && nonContiguousMode != NonContiguousMode::CONTINUOUS) {
        const auto* tbmmOut = TryRouteNonContiguousToTBMM(self, mat2, bias, out, cubeMathType, executor,
                                                          nonContiguousMode, transposeSelf, isBNeedSwapInnerTwoDim,
                                                          isBaddbmm);
        if (tbmmOut != nullptr) {
            return tbmmOut;
        }
    }

    const aclTensor* reformatSelf = nullptr;
    if (self->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGI("Self StorageFormat not FORMAT_FRACTAL_NZ.");
        reformatSelf = l0op::ReFormat(self, op::Format::FORMAT_ND);
    } else {
        reformatSelf = self;
    }
    CHECK_RET(reformatSelf != nullptr, nullptr);

    const aclTensor* reformatMat2 = nullptr;
    if (mat2->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGI("Mat2 StorageFormat not FORMAT_FRACTAL_NZ.");
        reformatMat2 = l0op::ReFormat(mat2, op::Format::FORMAT_ND);
    } else {
        reformatMat2 = mat2;
    }
    auto reformatOut = l0op::ReFormat(out, op::Format::FORMAT_ND);
    CHECK_RET(reformatOut != nullptr, nullptr);

    auto contiguousSelf = reformatSelf;
    auto contiguousMat2 = reformatMat2;

    // 原内轴转置
    if (transposeSelf) {
        contiguousSelf = executor->CreateView(self, SwapLastTwoDimValue(self->GetViewShape()), self->GetViewOffset());
    } else {
        contiguousSelf = l0op::Contiguous(self, executor);
    }
    CHECK_RET(contiguousSelf != nullptr, nullptr);

    if (transposeMat2) {
        contiguousMat2 = executor->CreateView(mat2, SwapLastTwoDimValue(mat2->GetViewShape()), mat2->GetViewOffset());
    } else {
        contiguousMat2 = l0op::Contiguous(mat2, executor);
    }
    CHECK_RET(contiguousMat2 != nullptr, nullptr);

    // weightnz storageshape刷新, 适配SwapLastTwoDimValue
    if (mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        contiguousMat2->SetStorageShape(mat2->GetStorageShape());
    }

    auto batchMatmulOut = ExecBatchMatmulOpWithBiasAndAttrsV2(contiguousSelf, contiguousMat2, bias, reformatOut,
                                                              transposeSelf, transposeMat2, cubeMathType, executor,
                                                              isBaddbmm);

    CHECK_RET(batchMatmulOut != nullptr, nullptr);

    // reformat成原来out的数据格式
    auto reformatBmmOut = l0op::ReFormat(batchMatmulOut, out->GetViewFormat());
    CHECK_RET(reformatBmmOut != nullptr, nullptr);

    return reformatBmmOut;
}

const aclTensor* ExecBatchMatmulOpWithBiasAndAttrsV2(const aclTensor* self, const aclTensor* mat2,
                                                     const aclTensor* bias, const aclTensor* out, bool adjX1,
                                                     bool adjX2, int8_t cubeMathType, aclOpExecutor* executor,
                                                     bool isBaddbmm)
{
    MmOpInfo matmulOpInfo;
    CreateBatchMatmulOpInfo(self, mat2, bias, out, matmulOpInfo, cubeMathType, isBaddbmm);

    auto selfCast = l0op::Cast(self, matmulOpInfo.support_info.self_dtype, executor);
    CHECK_RET(selfCast != nullptr, nullptr);
    auto mat2Cast = l0op::Cast(mat2, matmulOpInfo.support_info.mat2_dtype, executor);
    CHECK_RET(mat2Cast != nullptr, nullptr);

    // bias Contiguous cast
    auto contiguousBias = bias;
    if (contiguousBias != nullptr) {
        bool biasCastRes = ContiguousAndCastBias(bias, contiguousBias, matmulOpInfo.support_info.bias_dtype, executor);
        CHECK_RET(biasCastRes, nullptr);
    }

    // k,m,n=1特殊场景
    auto selfReshape = selfCast;
    auto mat2Reshape = mat2Cast;

    bool ifKEqual1 = false;
    CHECK_RET(ProcessEqual1Cases(selfCast, mat2Cast, matmulOpInfo, contiguousBias, adjX1, adjX2, selfReshape,
                                 mat2Reshape, executor, ifKEqual1) != -1,
              nullptr);
    auto selfTransdata = l0op::TransData(selfReshape, matmulOpInfo.support_info.self_format, 0, executor);
    CHECK_RET(selfTransdata != nullptr, nullptr);
    auto mat2Transdata = l0op::TransData(mat2Reshape, matmulOpInfo.support_info.mat2_format, 0, executor);
    CHECK_RET(mat2Transdata != nullptr, nullptr);

    const aclTensor* bmmOpOut = nullptr;
    bool enable16In32Out = NeedEnableFp32Output(self->GetDataType(), mat2->GetDataType(), out->GetDataType(),
                                                cubeMathType, bias);
    auto selfCastfp32 = selfTransdata;
    auto mat2Castfp32 = mat2Transdata;
    if (ifKEqual1) {
        if (enable16In32Out) {
            // 16in32out场景下升精度处理
            selfCastfp32 = l0op::Cast(selfTransdata, op::DataType::DT_FLOAT, executor);
            CHECK_RET(selfCastfp32 != nullptr, nullptr);
            mat2Castfp32 = l0op::Cast(mat2Transdata, op::DataType::DT_FLOAT, executor);
            CHECK_RET(mat2Castfp32 != nullptr, nullptr);
        }
        OP_LOGI("K=1: use Mul for the matrix product.");
        bmmOpOut = l0op::Mul(selfCastfp32, mat2Castfp32, executor);
    } else {
        bmmOpOut = GetBatchMatmulOp(selfTransdata, mat2Transdata, contiguousBias, matmulOpInfo, adjX1, adjX2, 0,
                                    executor, isBaddbmm);
    }

    CHECK_RET(bmmOpOut != nullptr, nullptr);

    auto transdataOut = l0op::TransData(bmmOpOut, matmulOpInfo.ori_info.output_format, 0, executor);
    CHECK_RET(transdataOut != nullptr, nullptr);

    return transdataOut;
}

const aclTensor* ExecBmmOpV2(const aclTensor* self, const aclTensor* mat2, const aclTensor* out, int8_t cubeMathType,
                             aclOpExecutor* executor, bool isBaddbmm)
{
    return ExecBmmOpWithBiasV2(self, mat2, nullptr, out, cubeMathType, executor, isBaddbmm);
}

bool CheckScaleAddShape(const op::Shape& a, const op::Shape& b, const op::Shape& c, const op::Shape& out)
{
    const size_t rank = a.GetDimNum();
    if ((rank != NUM_TWO && rank != NUM_THREE) || b.GetDimNum() != rank || c.GetDimNum() != rank || c != out) {
        return false;
    }
    if (rank == NUM_THREE && (a[0] <= 0 || a[0] != b[0] || a[0] != c[0])) {
        return false;
    }
    const size_t row = rank - PENULTIMATE_DIM;
    const size_t col = rank - LAST_DIM;
    return a[row] > 0 && a[col] > 0 && b[col] > 0 && a[col] == b[row] && c[row] == a[row] && c[col] == b[col];
}

bool CheckScaleAddSupport(const aclTensor* self, const aclTensor* matA, const aclTensor* matB, const aclTensor* out)
{
    if (!IsNpuArch3510Series() || op::GetCurrentPlatformInfo().GetCubeCoreNum() == 0) {
        return false;
    }
    const auto dtype = matA->GetDataType();
    if ((dtype != DataType::DT_FLOAT16 && dtype != DataType::DT_BF16) || matB->GetDataType() != dtype ||
        self->GetDataType() != dtype || out->GetDataType() != dtype) {
        return false;
    }
    if (!CheckScaleAddShape(matA->GetViewShape(), matB->GetViewShape(), self->GetViewShape(), out->GetViewShape())) {
        return false;
    }
    for (const auto* tensor : {matA, matB, self, out}) {
        if (tensor->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
            return false;
        }
    }
    return (op::IsContiguous(matA) || IsTransposeLastTwoDims(matA)) &&
           (op::IsContiguous(matB) || IsTransposeLastTwoDims(matB));
}

const aclTensor* ExecScaleAddOp(const aclTensor* self, const aclTensor* matA, const aclTensor* matB,
                                const aclScalar* alpha, const aclScalar* beta, int8_t cubeMathType,
                                aclOpExecutor* executor)
{
    MmOpInfo mmOpInfo = GetMatmulOpInfo(matA, matB, nullptr, nullptr, cubeMathType);
    auto& shape = mmOpInfo.shapeInfo;
    auto a = matA;
    auto b = matB;
    CHECK_RET(ContiguousAndCast(matA, a, shape.transposeX1, mmOpInfo.support_info.self_dtype, executor), nullptr);
    CHECK_RET(ContiguousAndCast(matB, b, shape.transposeX2, mmOpInfo.support_info.mat2_dtype, executor), nullptr);
    auto x3 = l0op::Contiguous(self, executor);
    CHECK_RET(x3 != nullptr, nullptr);
    x3 = l0op::ReFormat(x3, Format::FORMAT_ND);
    CHECK_RET(x3 != nullptr, nullptr);

    CHECK_RET(
        ProcessMNEqual1(a, b, mmOpInfo.support_info, shape.transposeX1, shape.transposeX2, executor) == ACLNN_SUCCESS,
        nullptr);
    auto aNd = l0op::ReFormat(a, Format::FORMAT_ND);
    CHECK_RET(aNd != nullptr, nullptr);
    auto bNd = l0op::ReFormat(b, Format::FORMAT_ND);
    CHECK_RET(bNd != nullptr, nullptr);
    return l0op::FusedMatMulWithScaleAddNd(aNd, bNd, nullptr, x3, alpha->ToFloat(), beta->ToFloat(), shape.transposeX1,
                                           shape.transposeX2, false, FUSED_MATMUL_INNER_PRECISE_HIGH_PERFORMANCE,
                                           executor);
}

bool checkFusedmm(const aclTensor* bias, const aclTensor* self, const aclTensor* mat2, const aclScalar* alpha,
                  const aclScalar* beta, int8_t cubeMathType, bool& isNeedSwapInnerTwoDim)
{
    // 空指针拦截
    if (bias == nullptr || self == nullptr || mat2 == nullptr) {
        return false;
    }
    // 空Tensor拦截
    if (self->IsEmpty() || mat2->IsEmpty()) {
        return false;
    }
    // alpha=1 beta=1
    if (!IsUnitCoefficient(alpha) || !IsUnitCoefficient(beta)) {
        return false;
    }
    // 仅支持hf32
    if (bias->GetDataType() != op::DataType::DT_FLOAT || self->GetDataType() != op::DataType::DT_FLOAT ||
        mat2->GetDataType() != op::DataType::DT_FLOAT || cubeMathType != USE_HF32) {
        return false;
    }
    // 仅支持mat1 mat2三维
    if (self->GetViewShape().GetDimNum() != NUM_THREE || mat2->GetViewShape().GetDimNum() != NUM_THREE) {
        return false;
    }
    // 仅支持二维或三维x3
    if (bias->GetViewShape().GetDimNum() != NUM_TWO && bias->GetViewShape().GetDimNum() != NUM_THREE) {
        return false;
    }
    // 不支持NZ
    if (mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ ||
        self->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        return false;
    }
    // 对shape校验，只支持多batch载入模板
    if (!CheckTransNonContiguousShapeSupport(self, mat2, nullptr)) {
        return false;
    }
    // 仅支持(n,b,k) (k,b,n)两种形式的mat2
    if (!Ops::NN::IsTransposeNonContiguous(mat2, isNeedSwapInnerTwoDim)) {
        return false;
    }
    // shape校验
    const auto& selfShape = self->GetViewShape();
    const auto& mat2Shape = mat2->GetViewShape();
    const auto& biasShape = bias->GetViewShape();
    int64_t aM = selfShape.GetDim(selfShape.GetDimNum() - NUM_TWO);
    int64_t bN = mat2Shape.GetDim(mat2Shape.GetDimNum() - 1);
    if (biasShape.GetDimNum() == NUM_TWO) {
        if (aM != biasShape.GetDim(0) || bN != biasShape.GetDim(1)) {
            return false;
        }
    } else {
        if ((biasShape.GetDim(0) != 1 && biasShape.GetDim(0) != selfShape.GetDim(0)) || aM != biasShape.GetDim(1) ||
            bN != biasShape.GetDim(NUM_TWO)) {
            return false;
        }
    }
    OP_LOGI("Check fusedmm success.");
    return true;
}

const aclTensor* ExecFusedmmOp(const aclTensor* bias, const aclTensor* self, const aclTensor* mat2, int8_t cubeMathType,
                               const bool isNeedSwapInnerTwoDim, aclOpExecutor* executor)
{
    // 处理mat2
    auto contiguousMat2 = mat2;
    auto transposeMat2 = false;
    if (isNeedSwapInnerTwoDim) {
        // Swap inner two axis (dim 1 & dim2) b1 b2 n k b1 b2 k n
        contiguousMat2 = executor->CreateView(
            mat2, SwapLastTwoDimValue(mat2->GetViewShape(), LAST_DIM, PENULTIMATE_DIM), mat2->GetViewOffset());
        op::Strides strides = mat2->GetViewStrides();
        const size_t size = strides.size();
        std::swap(strides[size - LAST_DIM], strides[size - NUM_TWO]);
        const_cast<aclTensor*>(contiguousMat2)->SetViewStrides(strides);
        transposeMat2 = true;
    }
    // 刷新oriShape
    auto mat2Cast = contiguousMat2;
    mat2Cast = executor->CreateView(contiguousMat2, contiguousMat2->GetViewShape(), contiguousMat2->GetStorageShape(),
                                    contiguousMat2->GetViewStrides(), contiguousMat2->GetViewOffset());
    CHECK_RET(mat2Cast != nullptr, nullptr);
    mat2Cast = SetTensorToNDFormat(mat2Cast);

    // 处理self
    auto transposeSelf = Ops::NN::IsTransposeLastTwoDims(self);
    auto reformatSelf = self;
    reformatSelf = l0op::ReFormat(self, op::Format::FORMAT_ND);
    CHECK_RET(reformatSelf != nullptr, nullptr);
    auto contiguousSelf = reformatSelf;
    if (transposeSelf) {
        contiguousSelf = executor->CreateView(self, SwapLastTwoDimValue(self->GetViewShape()), self->GetViewOffset());
    } else {
        contiguousSelf = l0op::Contiguous(self, executor);
    }
    CHECK_RET(contiguousSelf != nullptr, nullptr);

    // 处理bias
    auto reformatBias = bias;
    reformatBias = l0op::ReFormat(bias, op::Format::FORMAT_ND);
    auto contiguousBias = reformatBias;
    if (contiguousBias != nullptr) {
        bool biasCastRes = ContiguousAndCastBias(bias, contiguousBias, DataType::DT_FLOAT, executor);
        CHECK_RET(biasCastRes, nullptr);
    }

    // 执行fusedmm l0接口
    OP_LOGI("Entering l0op::FusedMatMulNd.");
    const char* fusedOpType = "add";
    const aclTensor* bmmOpOut = l0op::FusedMatMulNd(contiguousSelf, mat2Cast, nullptr, contiguousBias, transposeSelf,
                                                    transposeMat2, cubeMathType, fusedOpType,
                                                    FUSED_MATMUL_INNER_PRECISE_HIGH_PERFORMANCE, executor);
    return bmmOpOut;
}
} // namespace NN
} // namespace Ops
