/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_hardshrink.h"
#include "hardshrink.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_log.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t MAX_DIM_LEN = 8;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT,
                                                                                 op::DataType::DT_FLOAT16};

static inline const std::initializer_list<op::DataType>& GetDtypeSupportList()
{
    // 910/310P 不支持 BF16，910B/950 支持 BF16
    const auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch == Ops::Base::DAV_1001 || npuArch == Ops::Base::DAV_2002) {
        return ASCEND910_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910B_DTYPE_SUPPORT_LIST;
    }
}

// 检查输入和输出的数据类型是否在算子的支持列表内
static inline bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    // 检查输入的数据类型是否在算子的支持列表内
    auto dtypeSupportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, dtypeSupportList, return false);

    // 检查输出的数据类型是否在算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(out, dtypeSupportList, return false);
    return true;
}

// 检查阈值标量是否为 FLOAT/DOUBLE（Python float 以 DOUBLE 传入，内部统一按 float32 取值）
static inline bool CheckLambdDtypeValid(const aclScalar* lambd)
{
    auto dtype = lambd->GetDataType();
    if (dtype != op::DataType::DT_FLOAT && dtype != op::DataType::DT_DOUBLE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "lambd expected FLOAT or DOUBLE, but found %s.",
                op::ToString(dtype).GetString());
        return false;
    }
    return true;
}

// 检查输入和输出是否是空指针
static inline bool CheckNotNull(const aclTensor* self, const aclScalar* lambd, const aclTensor* out)
{
    // 检查输入是否是空指针
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(lambd, return false);
    // 检查输出是否是空指针
    OP_CHECK_NULL(out, return false);
    return true;
}

// 检查输入和输出的shape是否一致
static inline bool CheckShape(const aclTensor* self, const aclTensor* out)
{
    // self和out的shape必须一致
    OP_CHECK_SHAPE_NOT_EQUAL(self, out, return false);
    // self的维度必须小于等于8
    OP_CHECK_MAX_DIM(self, MAX_DIM_LEN, return false);
    return true;
}

// 检查私有格式（仅支持 ND）
static bool CheckFormat(const aclTensor* self, const aclTensor* out)
{
    // 算子原型仅声明 ND 格式，私有格式（FRACTAL_NZ 等 blocked 布局）全平台拦截：
    // kernel 按线性 ND 寻址，放行私有格式会静默错排
    if (op::IsPrivateFormat(self->GetStorageFormat()) || op::IsPrivateFormat(out->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private format is not supported, self [%s], out [%s].",
                op::ToString(self->GetStorageFormat()).GetString(), op::ToString(out->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclScalar* lambd, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, lambd, out), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckLambdDtypeValid(lambd), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查输入和输出的shape是否一致
    CHECK_RET(CheckShape(self, out), ACLNN_ERR_PARAM_INVALID);
    // 4. 检查私有格式
    CHECK_RET(CheckFormat(self, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecHardshrinkGetWorkspaceSize(const aclTensor* self, const aclScalar* lambd, aclTensor* out,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // 参数检查
    auto ret = CheckParams(self, lambd, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 空Tensor处理：workspaceSize=0，直接返回成功，不执行计算
    if (self->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 仅在 self 非连续时调用 Contiguous，连续输入直接使用
    const aclTensor* contiguousSelf = self;
    if (!IsContiguous(self)) {
        contiguousSelf = l0op::Contiguous(self, uniqueExecutor.get());
        CHECK_RET(contiguousSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 负值 lambd 防御性钳零
    float lambdFloat = lambd->ToFloat() < 0.0f ? 0.0f : lambd->ToFloat();

    // 执行L0算子
    const aclTensor* hardShrinkOut = l0op::HardShrink(contiguousSelf, lambdFloat, uniqueExecutor.get());
    CHECK_RET(hardShrinkOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 仅在 out dtype 与 self dtype 不同时调用 Cast
    const aclTensor* castOut = hardShrinkOut;
    if (out->GetDataType() != self->GetDataType()) {
        castOut = l0op::Cast(hardShrinkOut, out->GetDataType(), uniqueExecutor.get());
        CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 将计算结果拷贝到输出out，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(castOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    // 需要把 uniqueExecutor持有executor转移给executor
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnHardshrinkGetWorkspaceSize(const aclTensor* self, const aclScalar* lambd, aclTensor* out,
                                            uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnHardshrink, DFX_IN(self, lambd), DFX_OUT(out));
    return ExecHardshrinkGetWorkspaceSize(self, lambd, out, workspaceSize, executor);
}

aclnnStatus aclnnHardshrink(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHardshrink);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
