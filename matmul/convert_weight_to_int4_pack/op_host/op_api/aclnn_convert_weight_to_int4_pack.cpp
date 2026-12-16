/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <limits>
#include <exception>
#include <string>
#include <dlfcn.h>
#include "base/err_msg.h"
#include "runtime/mem.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_convert_weight_to_int4_pack.h"
#include "acl/acl_rt.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif
namespace {
const uint64_t INPUT_DIM_MIN_VALUE = 2;
const uint64_t INPUT_DIM_MAX_VALUE = 3;
const uint64_t GMM_WEIGHT_DIM = 3;
const uint64_t INT4_NUM_IN_BYTE = 2;
const int64_t INT4_NUM_IN_INT32 = 8;
const int64_t INT4_NUM_IN_32B = 64;
const int64_t C0_16 = 16;
const int64_t C0_32 = 32;
const int64_t CUBE_BLOCK_SIZE = 16;
// Bound the host int32 buffer byte count without imposing a product-specific memory limit.
const int64_t MAX_HOST_ELEMS = std::numeric_limits<int64_t>::max() / sizeof(int32_t);
const int64_t INT4_NZ_DIM_ID1 = 1;
const int64_t INT4_NZ_DIM_ID2 = 2;
const int64_t INT4_NZ_DIM_ID3 = 3;
const int64_t INT4_NZ_DIM_ID4 = 4;
const uint32_t FP32_TO_FP4_MASK = 0xFFC00000;
const std::unordered_map<uint32_t, uint32_t> FP32_BIT_TO_FP4_E2M1 = {
    {0x00000000, 0b0000}, // 0.0
    {0x3F000000, 0b0001}, // 0.5
    {0x3F800000, 0b0010}, // 1.0
    {0x3FC00000, 0b0011}, // 1.5
    {0x40000000, 0b0100}, // 2.0
    {0x40400000, 0b0101}, // 3.0
    {0x40800000, 0b0110}, // 4.0
    {0x40C00000, 0b0111}, // 6.0

    {0x80000000, 0b1000}, // -0.0
    {0xBF000000, 0b1001}, // -0.5
    {0xBF800000, 0b1010}, // -1.0
    {0xBFC00000, 0b1011}, // -1.5
    {0xC0000000, 0b1100}, // -2.0
    {0xC0400000, 0b1101}, // -3.0
    {0xC0800000, 0b1110}, // -4.0
    {0xC0C00000, 0b1111}, // -6.0
};

static const std::initializer_list<DataType> WEIGHT_DTYPE_SUPPORT_LIST = {DataType::DT_INT32, DataType::DT_FLOAT};
static const std::initializer_list<DataType> WEIGHTINT4PACK_DTYPE_SUPPORT_LIST = {
    DataType::DT_INT4, DataType::DT_INT32, DataType::DT_FLOAT4_E2M1, DataType::DT_FLOAT};

inline static bool CeilDiv(int64_t value, int64_t factor, int64_t& result)
{
    if (factor <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ceil division factor should be greater than 0, but actual is [%ld]", factor);
        return false;
    }
    result = (value + factor - 1) / factor;
    return true;
}

static uint32_t ConvertFp32ToFp4e2m1(int32_t data)
{
    uint32_t fp32_bits = static_cast<uint32_t>(data) & FP32_TO_FP4_MASK;
    auto it = FP32_BIT_TO_FP4_E2M1.find(fp32_bits);
    if (it != FP32_BIT_TO_FP4_E2M1.end()) {
        return it->second;
    }
    return 0b0000;
}

static int32_t PackToINT8(int32_t a, int32_t b, DataType dtype)
{
    if (dtype == DataType::DT_INT32) {
        // 将2个int4的数按照顺序交错排布存入到一个int8的数
        return static_cast<int32_t>(((static_cast<uint32_t>(b) & 0xF) << 4) | (static_cast<uint32_t>(a) & 0xF));
    }
    // 提取2个FP4数据并交错排布存入到一个int8的数
    return static_cast<int32_t>(((ConvertFp32ToFp4e2m1(b) & 0xF) << 4) | (ConvertFp32ToFp4e2m1(a) & 0xF));
}

static int64_t GetNdToNzC0Size(bool c032Flag)
{
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch == Ops::Base::DAV_3510) {
        if (c032Flag) {
            return static_cast<int64_t>(C0_32) / static_cast<int64_t>(INT4_NUM_IN_BYTE);
        } else {
            return static_cast<int64_t>(C0_16) / static_cast<int64_t>(INT4_NUM_IN_BYTE);
        }
    }

    return static_cast<int64_t>(INT4_NUM_IN_32B) / static_cast<int64_t>(INT4_NUM_IN_BYTE);
}

static void ConvertToB4Pack(const std::vector<int32_t>& weightData, std::vector<int8_t>& weightInt4PackData,
                            DataType dtype)
{
    size_t n = weightInt4PackData.size();
    for (size_t i = 0; i < n; ++i) {
        int32_t a = weightData[i * 2];
        int32_t b = weightData[i * 2 + 1];
        // 存入weightInt4PackData中，顺序交错排布
        weightInt4PackData[i] = PackToINT8(a, b, dtype);
    }
}

static bool IsFormatSupport(const aclTensor* input, Format format, const std::string& inputName)
{
    if (input != nullptr && input->GetStorageFormat() != format) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s's format should be ND. Actual is [%s].", inputName.c_str(),
                op::ToString(input->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

static bool IsFormatSupportWeightPack(const aclTensor* input, const std::string& inputName)
{
    if (input != nullptr && input->GetStorageFormat() != Format::FORMAT_ND &&
        input->GetStorageFormat() != Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s's format should be ND/NZ. Actual is [%s].", inputName.c_str(),
                op::ToString(input->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

static bool IsDimSupport(const aclTensor* input, std::vector<uint64_t>& dimRange, const std::string& inputName)
{
    if (input != nullptr &&
        (input->GetViewShape().GetDimNum() < dimRange[0] || input->GetViewShape().GetDimNum() > dimRange[1])) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s's dim should be in range [%lu, %lu]. Actual is [%zu].", inputName.c_str(),
                dimRange[0], dimRange[1], input->GetViewShape().GetDimNum());
        return false;
    }
    return true;
}

static bool CheckNotNull(const aclTensor* weight, const aclTensor* weightInt4Pack)
{
    OP_CHECK_NULL(weight, return false);
    OP_CHECK_NULL(weightInt4Pack, return false);
    return true;
}

static bool CheckContiguous(const aclTensor* weight, const aclTensor* weightInt4Pack)
{
    if (!IsContiguous(weight) || !IsContiguous(weightInt4Pack)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the input weight and weightInt4Pack only support contiguous Tensor");
        return false;
    }

    const int64_t weightViewOffset = weight->GetViewOffset();
    const int64_t weightStorageOffset = weight->GetStorageOffset();
    const int64_t packViewOffset = weightInt4Pack->GetViewOffset();
    const int64_t packStorageOffset = weightInt4Pack->GetStorageOffset();
    if (weightViewOffset != 0 || weightStorageOffset != 0 || packViewOffset != 0 || packStorageOffset != 0) {
        const std::string offsets = std::to_string(weightViewOffset) + ", " + std::to_string(weightStorageOffset) +
                                    ", " + std::to_string(packViewOffset) + ", " + std::to_string(packStorageOffset);
        constexpr char apiName[] = "aclnnConvertWeightToINT4Pack";
        constexpr char parameters
            [] = "weight view offset, weight storage offset, weightInt4Pack view offset, weightInt4Pack storage offset";
        constexpr char reason[] = "view and storage offsets must be 0";
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s got [%s] for [%s]. Expected zero offsets.", apiName,
                               offsets.c_str(), parameters);
        const std::vector<const char*> msgKey = {"param_names", "op_name", "incorrect_values", "reason"};
        const std::vector<const char*> msgValue = {parameters, apiName, offsets.c_str(), reason};
        REPORT_PREDEFINED_ERR_MSG("EZ0027", msgKey, msgValue);
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* weight, const aclTensor* weightInt4Pack)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(weight, WEIGHT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(weightInt4Pack, WEIGHTINT4PACK_DTYPE_SUPPORT_LIST, return false);
    if ((weight->GetDataType() == DataType::DT_INT32 && weightInt4Pack->GetDataType() != DataType::DT_INT32 &&
         weightInt4Pack->GetDataType() != DataType::DT_INT4) ||
        (weight->GetDataType() == DataType::DT_FLOAT && weightInt4Pack->GetDataType() != DataType::DT_FLOAT &&
         weightInt4Pack->GetDataType() != DataType::DT_FLOAT4_E2M1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Invalid dtype combination: weight dtype: %s, weightInt4Pack dtype: %s. Supported combination: "
                "weightInt4Pack dtype DT_INT32 or DT_INT4 with weight dtype DT_INT32. weightInt4Pack dtype DT_FLOAT or "
                "DT_FLOAT4_E2M1 with weight dtype DT_FLOAT",
                op::ToString(weight->GetDataType()).GetString(),
                op::ToString(weightInt4Pack->GetDataType()).GetString());
        return false;
    }
    return true;
}

static bool CheckFormatValid(const aclTensor* weight, const aclTensor* weightInt4Pack)
{
    CHECK_RET(IsFormatSupport(weight, Format::FORMAT_ND, "weight"), false);
    CHECK_RET(IsFormatSupportWeightPack(weightInt4Pack, "weightInt4Pack"), false);
    return true;
}

static bool CheckDimValid(const aclTensor* weight, const aclTensor* weightInt4Pack)
{
    std::vector<uint64_t> dimRange = {INPUT_DIM_MIN_VALUE, INPUT_DIM_MAX_VALUE};
    CHECK_RET(IsDimSupport(weight, dimRange, "weight"), false);
    CHECK_RET(IsDimSupport(weightInt4Pack, dimRange, "weightInt4Pack"), false);
    return true;
}

static bool CheckStorageShapeValid(const aclTensor* weightInt4Pack, int64_t weightInt4PackDimFirst,
                                   int64_t weightInt4PackDimLast, bool* c032Flag)
{
    size_t weightInt4PackViewDimNum = weightInt4Pack->GetViewShape().GetDimNum();
    size_t weightInt4PackDimNum = weightInt4Pack->GetStorageShape().GetDimNum();
    size_t expectedStorageDimNum = weightInt4PackViewDimNum + 2;
    if (weightInt4PackDimNum != expectedStorageDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "when weightInt4Pack's format is FORMAT_FRACTAL_NZ, its storage dim num should be view dim num "
                "plus 2, but view dim num is [%zu] and storage dim num is [%zu]",
                weightInt4PackViewDimNum, weightInt4PackDimNum);
        return false;
    }
    if (weightInt4PackViewDimNum == GMM_WEIGHT_DIM &&
        weightInt4Pack->GetStorageShape().GetDim(0) != weightInt4Pack->GetViewShape().GetDim(0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "when weightInt4Pack is a GMM tensor and its format is FORMAT_FRACTAL_NZ, its storage group "
                "should match its view group, but storage group is [%ld] and view group is [%ld]",
                weightInt4Pack->GetStorageShape().GetDim(0), weightInt4Pack->GetViewShape().GetDim(0));
        return false;
    }
    int64_t storageDim0 = weightInt4Pack->GetStorageShape().GetDim(weightInt4PackDimNum - INT4_NZ_DIM_ID4);
    int64_t storageDim1 = weightInt4Pack->GetStorageShape().GetDim(weightInt4PackDimNum - INT4_NZ_DIM_ID3);
    int64_t storageDim2 = weightInt4Pack->GetStorageShape().GetDim(weightInt4PackDimNum - INT4_NZ_DIM_ID2);
    int64_t storageDim3 = weightInt4Pack->GetStorageShape().GetDim(weightInt4PackDimNum - INT4_NZ_DIM_ID1);
    if (storageDim3 <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "weightInt4Pack's last storage dim should be greater than 0, but actual is [%ld]", storageDim3);
        return false;
    }
    int64_t expDim1 = 0;
    CHECK_RET(CeilDiv(weightInt4PackDimFirst, CUBE_BLOCK_SIZE, expDim1), false);
    NpuArch npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    DataType weightInt4PackDtype = weightInt4Pack->GetDataType();
    if (weightInt4PackDtype == DataType::DT_INT4) {
        int64_t lastDimSize = INT4_NUM_IN_32B;
        if (npuArch == Ops::Base::DAV_3510) {
            if (storageDim3 != C0_16 && storageDim3 != C0_32) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "when weightInt4Pack's datatype is int4 and platform is DAV_3510, "
                        "weightInt4Pack's last storage dim should be [%ld] or [%ld], but actual is [%ld]",
                        C0_16, C0_32, storageDim3);
                return false;
            }
            lastDimSize = storageDim3;
            if (c032Flag != nullptr) {
                *c032Flag = lastDimSize == C0_32;
            }
        }
        int64_t expDim0 = 0;
        CHECK_RET(CeilDiv(weightInt4PackDimLast, lastDimSize, expDim0), false);
        if ((storageDim0 != expDim0) || (storageDim1 != expDim1) || (storageDim2 != CUBE_BLOCK_SIZE) ||
            (storageDim3 != lastDimSize)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "when weightInt4Pack's datatype is int4 and format is FORMAT_FRACTAL_NZ, "
                    "weightInt4Pack's storage shape should be [%ld,%ld,%ld,%ld], "
                    "but actual is [%s]",
                    expDim0, expDim1, CUBE_BLOCK_SIZE, lastDimSize,
                    op::ToString(weightInt4Pack->GetStorageShape()).GetString());
            return false;
        }
    } else if (weightInt4PackDtype == DataType::DT_FLOAT4_E2M1) {
        int64_t lastDimSize = npuArch == Ops::Base::DAV_3510 ? C0_16 : INT4_NUM_IN_32B;
        int64_t expDim0 = 0;
        CHECK_RET(CeilDiv(weightInt4PackDimLast, lastDimSize, expDim0), false);
        if ((storageDim0 != expDim0) || (storageDim1 != expDim1) || (storageDim2 != CUBE_BLOCK_SIZE) ||
            (storageDim3 != lastDimSize)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "when weightInt4Pack's datatype is float4_e2m1 and format is FORMAT_FRACTAL_NZ, "
                    "weightInt4Pack's storage shape should be [%ld,%ld,%ld,%ld], "
                    "but actual is [%s]",
                    expDim0, expDim1, CUBE_BLOCK_SIZE, lastDimSize,
                    op::ToString(weightInt4Pack->GetStorageShape()).GetString());
            return false;
        }
    } else if (weightInt4PackDtype == DataType::DT_INT32 || weightInt4PackDtype == DataType::DT_FLOAT) {
        int64_t lastDimSize = npuArch == Ops::Base::DAV_3510 ? C0_16 / INT4_NUM_IN_INT32 : INT4_NUM_IN_INT32;
        int64_t expDim0 = 0;
        CHECK_RET(CeilDiv(weightInt4PackDimLast, lastDimSize, expDim0), false);
        if ((storageDim0 != expDim0) || (storageDim1 != expDim1) || (storageDim2 != CUBE_BLOCK_SIZE) ||
            (storageDim3 != lastDimSize)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "when weightInt4Pack's datatype is int32 or float and format is FORMAT_FRACTAL_NZ, "
                    "weightInt4Pack's storage shape should be [%ld,%ld,%ld,%ld], "
                    "but actual is [%s]",
                    expDim0, expDim1, CUBE_BLOCK_SIZE, lastDimSize,
                    op::ToString(weightInt4Pack->GetStorageShape()).GetString());
            return false;
        }
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "unsupported weightInt4Pack datatype [%s] for FORMAT_FRACTAL_NZ",
                op::ToString(weightInt4PackDtype).GetString());
        return false;
    }

    return true;
}

static bool CheckShapeValid(const aclTensor* weight, const aclTensor* weightInt4Pack, bool* c032Flag = nullptr)
{
    const size_t weightRank = weight->GetViewShape().GetDimNum();
    const size_t weightInt4PackRank = weightInt4Pack->GetViewShape().GetDimNum();
    if (weight->GetViewShape().GetShapeSize() == 0 || weightInt4Pack->GetViewShape().GetShapeSize() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight and weightInt4Pack do not support empty tensor.");
        return false;
    }
    if (weightRank != weightInt4PackRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "weight and weightInt4Pack dim num should be the same, but got [%zu] and [%zu].", weightRank,
                weightInt4PackRank);
        return false;
    }
    for (size_t i = 0; i + INPUT_DIM_MIN_VALUE < weightRank; ++i) {
        const int64_t weightDim = weight->GetViewShape().GetDim(i);
        const int64_t weightInt4PackDim = weightInt4Pack->GetViewShape().GetDim(i);
        if (weightDim != weightInt4PackDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "weight and weightInt4Pack shape should match on non-packed dims, but dim[%zu] is [%ld] and [%ld].",
                    i, weightDim, weightInt4PackDim);
            return false;
        }
    }

    size_t weightDimNum = weightRank - 1;
    size_t weightInt4PackDimNum = weightInt4PackRank - 1;
    int64_t weightDimFirst = weight->GetViewShape().GetDim(weightDimNum - 1);
    int64_t weightDimLast = weight->GetViewShape().GetDim(weightDimNum);
    int64_t weightInt4PackDimFirst = weightInt4Pack->GetViewShape().GetDim(weightInt4PackDimNum - 1);
    int64_t weightInt4PackDimLast = weightInt4Pack->GetViewShape().GetDim(weightInt4PackDimNum);

    if (weightInt4Pack->GetDataType() == DataType::DT_INT4 ||
        weightInt4Pack->GetDataType() == DataType::DT_FLOAT4_E2M1) {
        if (weightDimLast % INT4_NUM_IN_BYTE != 0) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID,
                "when weightInt4Pack's datatype is int4 or fp4, the last dim of weight should be even, Actual is %ld",
                weightDimLast);
            return false;
        }
        if (weightDimFirst != weightInt4PackDimFirst || weightDimLast != weightInt4PackDimLast) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "when weightInt4Pack's datatype is int4, "
                    "weight's size should be the same as weightInt4Pack's size, "
                    "but [%ld, %ld] does not equal [%ld, %ld]",
                    weightDimFirst, weightDimLast, weightInt4PackDimFirst, weightInt4PackDimLast);
            return false;
        }
    }
    if (weightInt4Pack->GetDataType() == DataType::DT_INT32 || weightInt4Pack->GetDataType() == DataType::DT_FLOAT) {
        if (weightDimLast % INT4_NUM_IN_INT32 != 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "when weightInt4Pack's datatype is int32 or fp32, "
                    "the last dim of weight should be a multiple of 8, Actual is %ld",
                    weightDimLast);
            return false;
        }
        if (weightDimFirst != weightInt4PackDimFirst || (weightDimLast / INT4_NUM_IN_INT32) != weightInt4PackDimLast) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "when weightInt4Pack's datatype is int32 or fp32, "
                    "weight's size first dim should be the same as weightInt4Pack's size first dim, "
                    "weight's size last dim should be 8 times weightInt4Pack's size last dim, "
                    "but got weight [%ld, %ld], and weightInt4Pack [%ld, %ld]",
                    weightDimFirst, weightDimLast, weightInt4PackDimFirst, weightInt4PackDimLast);
            return false;
        }
    }

    if (weightInt4Pack->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
        return CheckStorageShapeValid(weightInt4Pack, weightInt4PackDimFirst, weightInt4PackDimLast, c032Flag);
    }
    return true;
}

static aclnnStatus ParamsCheck(const aclTensor* weight, const aclTensor* weightInt4Pack, bool& c032Flag)
{
    c032Flag = false;
    CHECK_RET(CheckNotNull(weight, weightInt4Pack), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckContiguous(weight, weightInt4Pack), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(weight, weightInt4Pack), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormatValid(weight, weightInt4Pack), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDimValid(weight, weightInt4Pack), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(weight, weightInt4Pack, &c032Flag), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static bool TransNdToNz(std::vector<int8_t>& weightArray, const Shape& weightShape, bool c032Flag)
{
    int64_t weightDimNum = weightShape.GetDimNum();
    int64_t k = weightShape.GetDim(weightDimNum - 2); // weightDimNum - 2为k轴索引
    int64_t n = weightShape.GetDim(weightDimNum - 1) /
                2; // weightDimNum - 1为k轴索引，因为用int8_t表示int4，所以需要除以2
    int64_t g = 1;
    if (n == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The inner axis of weightInt4PackData should not be 0.");
        return false;
    }

    int64_t c0SizeInt8 = GetNdToNzC0Size(c032Flag);
    if (c0SizeInt8 == 0) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_RUNTIME_ERROR, "The nz storage shape c0 size should not be 0.");
        const std::vector<const char*> msgKey = {"message"};
        const std::vector<const char*> msgValue = {"The nz storage shape c0 size should not be 0."};
        REPORT_PREDEFINED_ERR_MSG("EZ1001", msgKey, msgValue);
        return false;
    }
    // k为外轴，n为内轴，外轴按16对齐，内轴按32B对齐，(k, n) -> (n1,k1,16,c0SizeInt8)
    int64_t k1 = 0;
    int64_t n1 = 0;
    CHECK_RET(CeilDiv(k, CUBE_BLOCK_SIZE, k1), false);
    CHECK_RET(CeilDiv(n, c0SizeInt8, n1), false);
    int64_t groupNzSize = k1 * CUBE_BLOCK_SIZE * n1 * c0SizeInt8;
    int64_t weightNzSize = groupNzSize;
    if (weightDimNum == GMM_WEIGHT_DIM) {
        g = weightShape.GetDim(0);
        weightNzSize = g * weightNzSize;
    }
    std::vector<int8_t> weightNzArray(weightNzSize, 0);
    for (size_t idxG = 0; idxG < static_cast<size_t>(g); idxG++) {
        for (size_t idx = 0; idx < static_cast<size_t>(k * n); idx++) {
            size_t idxK = idx / n;
            size_t idxN = idx % n;
            size_t idxK0 = idxK % CUBE_BLOCK_SIZE;
            size_t idxK1 = idxK / CUBE_BLOCK_SIZE;
            size_t idxN0 = idxN % c0SizeInt8;
            size_t idxN1 = idxN / c0SizeInt8;
            weightNzArray[idxN1 * k1 * CUBE_BLOCK_SIZE * c0SizeInt8 + idxK1 * c0SizeInt8 * CUBE_BLOCK_SIZE +
                          idxK0 * c0SizeInt8 + idxN0 + idxG * groupNzSize] = weightArray[idx + idxG * k * n];
        }
    }
    weightArray = weightNzArray;
    return true;
}

static void TransOriginalShape(aclTensor* weightInt4Pack)
{
    auto viewShape = weightInt4Pack->GetViewShape();
    weightInt4Pack->SetOriginalShape(viewShape);
    OP_LOGD("The correction of the original shape for weightInt4PackNZ is completed.");
}

// Synchronous D2H/H2D is rejected while this thread is in GLOBAL aclGraph capture.
// RELAXED mode executes the copies immediately and does not record them.
// The runtime entry is resolved with dlsym so op_api UT can link against aclrt_stub,
// which does not define this symbol. A missing symbol means capture is not in use.
using CaptureExchangeFn = aclError (*)(aclmdlRICaptureMode*);

static CaptureExchangeFn GetCaptureExchangeFn()
{
    static CaptureExchangeFn fn = []() -> CaptureExchangeFn {
        void* handle = dlopen(nullptr, RTLD_LAZY);
        if (handle == nullptr) {
            return nullptr;
        }
        return reinterpret_cast<CaptureExchangeFn>(dlsym(handle, "aclmdlRICaptureThreadExchangeMode"));
    }();
    return fn;
}

class CaptureRelaxedGuard {
public:
    CaptureRelaxedGuard()
    {
        exchange_ = GetCaptureExchangeFn();
        if (exchange_ == nullptr) {
            return;
        }
        aclmdlRICaptureMode requested = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
        if (exchange_(&requested) != ACL_SUCCESS) {
            return;
        }
        previous_ = requested;
        active_ = true;
    }

    ~CaptureRelaxedGuard()
    {
        if (active_) {
            exchange_(&previous_);
        }
    }

    CaptureRelaxedGuard(const CaptureRelaxedGuard&) = delete;
    CaptureRelaxedGuard& operator=(const CaptureRelaxedGuard&) = delete;

private:
    CaptureExchangeFn exchange_ = nullptr;
    bool active_ = false;
    aclmdlRICaptureMode previous_ = ACL_MODEL_RI_CAPTURE_MODE_GLOBAL;
};
} // namespace

aclnnStatus aclnnConvertWeightToINT4PackGetWorkspaceSize(const aclTensor* weight, aclTensor* weightInt4Pack,
                                                         uint64_t* workspaceSize, aclOpExecutor** executor)
try {
    CHECK_RET(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    bool c032Flag = false;
    auto checkRet = ParamsCheck(weight, weightInt4Pack, c032Flag);
    CHECK_RET(checkRet == ACLNN_SUCCESS, checkRet);
    *workspaceSize = 0;
    *executor = nullptr;
    auto shapeSize = weight->GetViewShape().GetShapeSize();
    OP_CHECK(
        shapeSize > 0 && shapeSize < MAX_HOST_ELEMS,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Host element count [%ld] should be in (0, %ld)", shapeSize, MAX_HOST_ELEMS),
        return ACLNN_ERR_PARAM_INVALID);

    // 从device拷贝数据到host。捕获期间切到 RELAXED，避免 GLOBAL 捕获拒绝同步拷贝。
    CaptureRelaxedGuard captureGuard;
    std::vector<int32_t> weightData(shapeSize, 0);
    auto ret = aclrtMemcpy(weightData.data(), weightData.size() * sizeof(weightData[0]), weight->GetTensor()->GetAddr(),
                           weightData.size() * sizeof(weightData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    OP_CHECK(ret == ACL_SUCCESS, OP_LOGE_WITHOUT_REPORT(ret, "copy result from device to host failed."),
             return ACLNN_ERR_RUNTIME_ERROR);
    // 从原先的1个int32的数承载1个int4的数改变成用1个int8的数承载2个int4的数，size缩减为原来的一半
    std::vector<int8_t> weightInt4PackData(shapeSize / 2, 0);
    ConvertToB4Pack(weightData, weightInt4PackData, weight->GetDataType());
    auto weightShape = weight->GetViewShape();
    // 如果weightInt4Pack是FRACTAL_NZ，需要对ND数据重排为FRACTAL_NZ输出, original shape需要跟随view shape
    if (weightInt4Pack->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
        ret = TransNdToNz(weightInt4PackData, weightShape, c032Flag);
        CHECK_RET(ret, ACLNN_ERR_PARAM_INVALID);
        TransOriginalShape(weightInt4Pack);
    }

    // 从host拷贝数据到device
    ret = aclrtMemcpy(weightInt4Pack->GetTensor()->GetAddr(), weightInt4PackData.size() * sizeof(weightInt4PackData[0]),
                      weightInt4PackData.data(), weightInt4PackData.size() * sizeof(weightInt4PackData[0]),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    OP_CHECK(ret == ACL_SUCCESS, OP_LOGE_WITHOUT_REPORT(ret, "copy result from host to device failed."),
             return ACLNN_ERR_RUNTIME_ERROR);
    return ACLNN_SUCCESS;
} catch (const std::exception& e) {
    OP_LOGE(ACLNN_ERR_INNER, "Weight conversion failed: %s", e.what());
    return ACLNN_ERR_INNER;
}

aclnnStatus aclnnConvertWeightToINT4Pack([[maybe_unused]] void* workspace, [[maybe_unused]] uint64_t workspaceSize,
                                         [[maybe_unused]] aclOpExecutor* executor, [[maybe_unused]] aclrtStream stream)
{
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
