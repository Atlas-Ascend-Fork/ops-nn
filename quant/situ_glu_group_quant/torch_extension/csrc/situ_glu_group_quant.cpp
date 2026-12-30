/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {
namespace {
// Situ激活gate/up拆分因子：x最后一维为2H，激活输出最后一维为H
constexpr int64_t kSplitFactor = 2;
// MX量化块大小：每32个元素共享一个scale；scale最后一维对齐数=2
constexpr int64_t kMxBlockSize = 32;
constexpr int64_t kScaleAlignNum = 2;
// quant_mode取值：1 = HIFLOAT4量化（仅ascend960dt和ascend960pr支持）
constexpr int64_t kQuantModeHiF4 = 1;
// HIFLOAT4为4-bit浮点，每字节存储2个元素：y以uint8承载，最后一维为元素数的一半
constexpr int64_t kHiF4PerByte = 2;
// HIFLOAT4量化块大小：每64个元素共享一个4字节的scale
constexpr int64_t kHiF4BlockSize = 64;
// aclDataType枚举值：42=ACL_HIFLOAT4，43=ACL_HIFLOAT4_SCALE（写法与swiglu_hi_f4_quant的torch扩展相同）
constexpr aclDataType kAclHiFloat4 = static_cast<aclDataType>(42);
constexpr aclDataType kAclHiFloat4Scale = static_cast<aclDataType>(43);
// scaleAlg是aclnnSituGluGroupQuantV2的预留参数：当前不参与计算，也不会传到算子。
// torch扩展对外接口不暴露该参数，这里固定传0。
constexpr int64_t kScaleAlgReserved = 0;

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}

bool TensorAbsent(const c10::optional<at::Tensor>& tensor) { return !tensor.has_value() || !tensor->defined(); }

// 判断aclnn接口在当前安装的算子包中是否可用（两段式接口的符号都存在），
// 写法与clipped_swiglu的torch扩展一致。
bool CheckAclnnApiAvailable(const char* aclnnName)
{
    const std::string workspaceName = std::string(aclnnName) + "GetWorkspaceSize";
    return GetOpApiFuncAddr(aclnnName) != nullptr && GetOpApiFuncAddr(workspaceName.c_str()) != nullptr;
}
} // namespace

std::tuple<at::Tensor, at::Tensor> situ_glu_group_quant(const at::Tensor& x, const c10::optional<at::Tensor>& weight,
                                                        const c10::optional<at::Tensor>& group_index, double beta,
                                                        double linearBeta, bool activate_left, int64_t axis,
                                                        int64_t quant_mode, int64_t dst_type, double dst_type_max,
                                                        std::string round_mode, int64_t group_list_type)
{
    // 入参校验：设备/维度/数据类型/取值范围；更全的约束由 aclnn 壳防呆拦截。
    // group_index 可选（owner 决策）：不传 = 全行模式（所有行参与计算，由
    // kernel fullRowsMode 处理）；传 = 分组稀疏语义（count 模式按累加和、cumsum
    // 模式按最后一个元素确定有效行数，padding 跳行）。
    const bool isGrouped = !TensorAbsent(group_index);
    const bool hasWeight = !TensorAbsent(weight);
    CheckNpuTensor(x, "x");
    TORCH_CHECK(x.dim() >= 1, "x must be at least 1-dimensional, but got ", x.dim());
    const int64_t lastDim = x.size(x.dim() - 1);
    const int64_t epr = lastDim / kSplitFactor;
    TORCH_CHECK(lastDim > 0 && lastDim % kSplitFactor == 0, "x last dim must be positive and even, but got ", lastDim);
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "x dtype must be float16 or bfloat16, but got ", x.scalar_type());
    if (isGrouped) {
        TORCH_CHECK(group_index->scalar_type() == at::kLong, "group_index must be int64, but got ",
                    group_index->scalar_type());
    }
    if (hasWeight) {
        TORCH_CHECK(weight->scalar_type() == at::kFloat, "weight must be float32, but got ", weight->scalar_type());
    }
    TORCH_CHECK(beta > 0.0, "beta must be greater than 0, but got ", beta);
    // linearBeta: <= 0 disables the up-branch tanh soft-clamp (up passthrough);
    // > 0 enables it — any value is legal, no rejection.

    // 扩展属性（situ_mx_quant caliber）：取值约束与 host tiling 校验口径一致。
    // dst_type_max 与 round_mode 在 HIFLOAT4 量化下不生效，只在 MX 量化下校验。
    TORCH_CHECK(axis == -1, "axis only supports -1 currently, but got ", axis);
    const bool isHiF4 = (quant_mode == kQuantModeHiF4);
    TORCH_CHECK(quant_mode == 0 || isHiF4,
                "quant_mode only supports 0 (mx quantization) and 1 (hifloat4 quantization), ", "but got ", quant_mode);
    if (isHiF4) {
        TORCH_CHECK(dst_type == 42, "dst_type must be 42 (HIFLOAT4) when quant_mode=1, but got ", dst_type);
        // the hifloat4 kernel takes the valid row count as the sum of group_index, i.e. count mode only
        TORCH_CHECK(group_list_type == 1, "group_list_type must be 1 (count mode) when quant_mode=1, but got ",
                    group_list_type);
    } else {
        TORCH_CHECK(dst_type == 36, "dst_type must be 36 (FP8_E4M3FN) when quant_mode=0, but got ", dst_type);
        TORCH_CHECK(dst_type_max >= 0.0, "dst_type_max must be >= 0, but got ", dst_type_max);
        TORCH_CHECK(round_mode == "rint", "round_mode only supports \"rint\" when quant_mode=0, but got \"", round_mode,
                    "\"");
        TORCH_CHECK(group_list_type == 0 || group_list_type == 1,
                    "group_list_type must be 0 (cumsum mode) or 1 (count mode), but got ", group_list_type);
    }

    char* roundModePtr = const_cast<char*>(round_mode.data());
    if (isHiF4) {
        // 输出y：HIFLOAT4按fp4x2打包为uint8，最后一维为EPR的一半
        auto yShape = op_infer::array_to_small_vector(x.sizes());
        yShape[x.dim() - 1] = epr / kHiF4PerByte;
        // 输出y_scale：最后一维替换为ceil(EPR / 64)，再追加长度为1的对齐维
        auto yScaleShape = op_infer::array_to_small_vector(x.sizes());
        yScaleShape[x.dim() - 1] = (epr + kHiF4BlockSize - 1) / kHiF4BlockSize;
        yScaleShape.push_back(1);

        // y以uint8存储（HIFLOAT4按fp4x2打包），scale为float32（HIFLOAT4_SCALE），
        // 通过TensorWrapper按aclnn侧声明的ACL_HIFLOAT4/ACL_HIFLOAT4_SCALE类型下发
        at::Tensor y = at::empty(yShape, x.options().dtype(at::kByte));
        at::Tensor y_scale = at::empty(yScaleShape, x.options().dtype(at::kFloat));
        TensorWrapper yWrapper{y, kAclHiFloat4};
        TensorWrapper yScaleWrapper{y_scale, kAclHiFloat4Scale};
        // HIFLOAT4量化仅由aclnnSituGluGroupQuantV2支持（aclnnSituGluGroupQuant只接受quant_mode=0）。
        // V2接口随算子包提供；当前算子包不含V2时无法退回V1接口，这里直接给出明确报错。
        static const bool hasSituGluGroupQuantV2 = CheckAclnnApiAvailable("aclnnSituGluGroupQuantV2");
        TORCH_CHECK(hasSituGluGroupQuantV2,
                    "quant_mode=1 (hifloat4 quantization) requires aclnnSituGluGroupQuantV2, which is not provided "
                    "by the installed CANN operator package. Please upgrade the operator package.");
        ACLNN_CMD(aclnnSituGluGroupQuantV2, x, weight, group_index, beta, linearBeta, activate_left, axis, quant_mode,
                  kScaleAlgReserved, dst_type, dst_type_max, roundModePtr, group_list_type, yWrapper, yScaleWrapper);
        return std::make_tuple(y, y_scale);
    }

    // 输出y：shape与x一致，最后一维减半（gate/up激活输出）
    auto yShape = op_infer::array_to_small_vector(x.sizes());
    yShape[x.dim() - 1] = epr;

    // 输出y_scale：最后一维替换为ceil(EPR / 64)，再追加长度为kScaleAlignNum的维度
    constexpr int64_t scaleGroupSize = kScaleAlignNum * kMxBlockSize;
    auto y_scaleShape = yShape;
    y_scaleShape[x.dim() - 1] = (epr + scaleGroupSize - 1) / scaleGroupSize;
    y_scaleShape.push_back(kScaleAlignNum);

    // y固定e4m3fn、y_scale固定e8m0。均用at::empty按目标dtype直接申请：
    // NPU zero_算子不支持FP8/E8M0 dtype，禁止用at::zeros初始化FP8类输出。
    at::Tensor y = at::empty(yShape, x.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor y_scale = at::empty(y_scaleShape, x.options().dtype(at::ScalarType::Float8_e8m0fnu));

    // 拉起aclnnSituGluGroupQuant kernel，入参顺序与aclnn接口定义一致。
    // 注意：aclnn C接口的浮点标量原型为double（勿按文档float截断，否则按ABI错位读参）。
    ACLNN_CMD(aclnnSituGluGroupQuant, x, weight, group_index, beta, linearBeta, activate_left, axis, quant_mode,
              dst_type, dst_type_max, roundModePtr, group_list_type, y, y_scale);

    return std::make_tuple(y, y_scale);
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("situ_glu_group_quant", &cann_ops_nn::quant::situ_glu_group_quant, "SituGluGroupQuant on NPU");
}
