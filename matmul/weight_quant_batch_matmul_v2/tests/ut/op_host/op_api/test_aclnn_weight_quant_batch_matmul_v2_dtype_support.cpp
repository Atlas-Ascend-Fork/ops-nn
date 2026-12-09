/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gmock/gmock.h>
#include "gtest/gtest.h"

// Include the implementation to test helpers guarded by CheckSocValid. Rename its API and
// dependency symbols so existing cases still call the production shared library.
#pragma push_macro("OP_LOG_LIBOPAPI_ONLY")
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "opdev/platform.h"
#include "opdev/op_log.h"

// Load dependency headers before applying their test-only aliases.
#include "matmul/common/op_host/op_api/matmul_util.h"
#include "../../../../op_host/op_api/weight_quant_batch_matmul_v2.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"

namespace {
template <typename Result>
struct UnexpectedDtypeDependency {
    const char* name;

    template <typename... Args>
    Result operator()(Args&&...) const
    {
        ADD_FAILURE() << "Dtype-list helpers must not call " << name;
        return {};
    }
};
} // namespace

extern "C" int32_t WqbmDtypeSupportUtCheckLogLevel(int32_t, int32_t)
{
    ADD_FAILURE() << "Dtype-list helpers must not call the API-body logger";
    return 0;
}

extern "C" void WqbmDtypeSupportUtDlogRecord(int32_t, int32_t, const char*, ...)
{
    ADD_FAILURE() << "Dtype-list helpers must not call the API-body logger";
}

namespace wqbm_dtype_support_ut_l0op {
constexpr UnexpectedDtypeDependency<const aclTensor*> Contiguous{"Contiguous"};
constexpr UnexpectedDtypeDependency<const aclTensor*> Transpose{"Transpose"};
constexpr UnexpectedDtypeDependency<const aclTensor*> TransData{"TransData"};
constexpr UnexpectedDtypeDependency<const aclTensor*> ReFormat{"ReFormat"};
constexpr UnexpectedDtypeDependency<const aclTensor*> ViewCopy{"ViewCopy"};
constexpr UnexpectedDtypeDependency<const aclTensor*> WeightQuantBatchMatmulV2{"WeightQuantBatchMatmulV2"};
} // namespace wqbm_dtype_support_ut_l0op

namespace Ops {
namespace NN {
constexpr UnexpectedDtypeDependency<op::Shape> WqbmDtypeSupportUtSwapLastTwoDimValue{"SwapLastTwoDimValue"};
constexpr UnexpectedDtypeDependency<bool> WqbmDtypeSupportUtIsTransposeLastTwoDims{"IsTransposeLastTwoDims"};
} // namespace NN
} // namespace Ops

// Isolate only the unused opbase logger; the four helpers retain their real SDK OP_LOGE.
#pragma push_macro("CheckLogLevel")
#pragma push_macro("DlogRecord")
#undef CheckLogLevel
#undef DlogRecord
#define CheckLogLevel WqbmDtypeSupportUtCheckLogLevel
#define DlogRecord WqbmDtypeSupportUtDlogRecord
#include "log/log.h"

#define aclnnWeightQuantBatchMatmulV2GetWorkspaceSize WqbmDtypeSupportUtV2GetWorkspaceSize
#define aclnnWeightQuantBatchMatmulV3GetWorkspaceSize WqbmDtypeSupportUtV3GetWorkspaceSize
#define aclnnWeightQuantBatchMatmulNzGetWorkspaceSize WqbmDtypeSupportUtNzGetWorkspaceSize
#define aclnnWeightQuantBatchMatmulV2 WqbmDtypeSupportUtV2Run
#define aclnnWeightQuantBatchMatmulV3 WqbmDtypeSupportUtV3Run
#define aclnnWeightQuantBatchMatmulNz WqbmDtypeSupportUtNzRun
#define l0op wqbm_dtype_support_ut_l0op
#define SwapLastTwoDimValue WqbmDtypeSupportUtSwapLastTwoDimValue
#define IsTransposeLastTwoDims WqbmDtypeSupportUtIsTransposeLastTwoDims
#include "../../../../op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp"
#undef IsTransposeLastTwoDims
#undef SwapLastTwoDimValue
#undef l0op
#undef aclnnWeightQuantBatchMatmulNz
#undef aclnnWeightQuantBatchMatmulV3
#undef aclnnWeightQuantBatchMatmulV2
#undef aclnnWeightQuantBatchMatmulNzGetWorkspaceSize
#undef aclnnWeightQuantBatchMatmulV3GetWorkspaceSize
#undef aclnnWeightQuantBatchMatmulV2GetWorkspaceSize
#pragma pop_macro("DlogRecord")
#pragma pop_macro("CheckLogLevel")
#pragma pop_macro("OP_LOG_LIBOPAPI_ONLY")

TEST(WeightQuantBatchMatmulDtypeSupportTest, UnsupportedArchitectureReturnsEmptyLists)
{
    op::NpuArchManager archManager(NpuArch::DAV_1001);
    EXPECT_THAT(GetAntiQuantScaleDtypeSupportList(), testing::SizeIs(0));
    EXPECT_THAT(GetXDtypeSupportList(), testing::SizeIs(0));
    EXPECT_THAT(GetYDtypeSupportList(), testing::SizeIs(0));
    EXPECT_THAT(GetWeightDtypeSupportList(), testing::SizeIs(0));
}

TEST(WeightQuantBatchMatmulDtypeSupportTest, Dav3510ReturnsItsSupportedDtypes)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    EXPECT_THAT(GetAntiQuantScaleDtypeSupportList(),
                testing::ElementsAre(op::DataType::DT_FLOAT16, op::DataType::DT_BF16, op::DataType::DT_FLOAT8_E8M0));
    EXPECT_THAT(GetXDtypeSupportList(), testing::ElementsAre(op::DataType::DT_FLOAT16, op::DataType::DT_BF16));
    EXPECT_THAT(GetYDtypeSupportList(), testing::ElementsAre(op::DataType::DT_FLOAT16, op::DataType::DT_BF16));
    EXPECT_THAT(GetWeightDtypeSupportList(),
                testing::ElementsAre(op::DataType::DT_INT8, op::DataType::DT_INT4, op::DataType::DT_FLOAT8_E4M3FN,
                                     op::DataType::DT_HIFLOAT8, op::DataType::DT_FLOAT4_E2M1));
}
