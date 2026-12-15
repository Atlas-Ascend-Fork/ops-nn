/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "infer_datatype_context_faker.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/transpose_quant_batch_mat_mul_proto.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"

namespace {
class TransposeQuantBatchMatMulInferShape : public testing::Test {};

// pass cases
TEST_F(TransposeQuantBatchMatMulInferShape, Basic01)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// pass cases
TEST_F(TransposeQuantBatchMatMulInferShape, Basic02)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(27)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// pass cases
TEST_F(TransposeQuantBatchMatMulInferShape, Basic03)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// pass cases
TEST_F(TransposeQuantBatchMatMulInferShape, Basic04)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(27)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

//  fail cases
TEST_F(TransposeQuantBatchMatMulInferShape, InvalidBatchSplitFactor)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x1_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(27)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

//  fail cases
TEST_F(TransposeQuantBatchMatMulInferShape, InvalidK)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 256};
    gert::Shape x2_shape = {16, 256, 128};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x1_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(27)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

//  fail cases
TEST_F(TransposeQuantBatchMatMulInferShape, InvalidN)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 256};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {256};
    gert::Shape expect_output_shape = {32, 16, 256};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x1_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(27)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(TransposeQuantBatchMatMulInferShape, TQBMM_mxfp8)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32, 16, 8, 2};
    gert::Shape x2_scale_shape = {16, 8, 128, 2};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(TransposeQuantBatchMatMulInferShape, InvalidPermX1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {16, 32, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {16, 32, 8, 2};
    gert::Shape x2_scale_shape = {16, 8, 128, 2};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(TransposeQuantBatchMatMulInferShape, InvalidPermX2)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {512, 16, 128};
    gert::Shape x1_scale_shape = {32, 16, 8, 2};
    gert::Shape x2_scale_shape = {8, 16, 128, 2};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(TransposeQuantBatchMatMulInferShape, InvalidPermY)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    // M = 36
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x1_scale_shape = {32, 16, 8, 2};
    gert::Shape x2_scale_shape = {16, 8, 128, 2};
    gert::Shape expect_output_shape = {16, 32, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// pass case: perm_x2 = {0, 2, 1} legal variant (x2 origin shape is [batch, n, k])
TEST_F(TransposeQuantBatchMatMulInferShape, BasicPermX2_0_2_1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 128, 512};
    gert::Shape x1_scale_shape = {32};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 2, 1})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// pass case: HIFP8 dtype (x1Scale may be absent, x2Scale is UINT64)
TEST_F(TransposeQuantBatchMatMulInferShape, BasicHifp8)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {32, 16, 512};
    gert::Shape x2_shape = {16, 512, 128};
    gert::Shape x2_scale_shape = {128};
    gert::Shape expect_output_shape = {32, 16, 128};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, nullptr, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// weight-NZ x2 到 infershape 时带的是 FRACTAL_NZ 的 5 维 storage shape {batch, n1, k1, k0, n0}，\n// 必须先折回逻辑
// {batch, k, n} 再做 permX2 转置，否则会因维数不匹配直接失败。
TEST_F(TransposeQuantBatchMatMulInferShape, WeightNzStorageShapeFold)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::StorageShape x1Shape = {{32, 16, 512}, {32, 16, 512}};
    gert::StorageShape x2Shape = {{16, 512, 128}, {16, 8, 32, 16, 16}};
    gert::StorageShape x1ScaleShape = {{32}, {32}};
    gert::StorageShape x2ScaleShape = {{128}, {128}};
    gert::Shape expectOutputShape = {32, 16, 128};
    gert::StorageShape outputShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectOutputShape));
}

// A five-dim x2 that is not FRACTAL_NZ is not a valid storage shape; it must keep failing.
TEST_F(TransposeQuantBatchMatMulInferShape, NonNzFiveDimX2Fails)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1Shape = {32, 16, 512};
    gert::Shape x2Shape = {16, 8, 32, 16, 16};
    gert::Shape x1ScaleShape = {32};
    gert::Shape x2ScaleShape = {128};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// weight-NZ 配合 permX2={0,2,1}（K-N 互换）时，折叠后的逻辑形状仍需正确参与转置。
TEST_F(TransposeQuantBatchMatMulInferShape, WeightNzTransposedX2Fold)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::StorageShape x1Shape = {{32, 16, 512}, {32, 16, 512}};
    gert::StorageShape x2Shape = {{16, 128, 512}, {16, 32, 8, 16, 16}};
    gert::StorageShape x1ScaleShape = {{32}, {32}};
    gert::StorageShape x2ScaleShape = {{128}, {128}};
    gert::Shape expectOutputShape = {32, 16, 128};
    gert::StorageShape outputShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 2, 1})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectOutputShape));
}

// weight-NZ 的 batch 维为动态（-1）时，折叠仍需返回成功并保持动态维。
TEST_F(TransposeQuantBatchMatMulInferShape, WeightNzDynamicBatchFold)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::StorageShape x1Shape = {{32, -1, 512}, {32, -1, 512}};
    gert::StorageShape x2Shape = {{-1, 512, 128}, {-1, 8, 32, 16, 16}};
    gert::StorageShape x1ScaleShape = {{32}, {32}};
    gert::StorageShape x2ScaleShape = {{128}, {128}};
    gert::Shape expectOutputShape = {32, -1, 128};
    gert::StorageShape outputShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT8_E5M2, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectOutputShape));
}

// Shared MXFP4-NZ byte-basis InferShape fixture values (all 7 cases below).
constexpr int64_t kAiCoreCnt = 64;
constexpr int64_t kM = 32;              // x1 m
constexpr int64_t kBatch = 16;          // b
constexpr int64_t kLogicalK = 512;      // x1 logical fp4 k
constexpr int64_t kLogicalN = 128;      // logical n
constexpr int64_t kByteN = 64;          // n/2 bytes (perm_x2 = [0, 1, 2] packed n)
constexpr int64_t kByteK = 256;         // k/2 bytes (perm_x2 = [0, 2, 1] packed k)
constexpr int64_t kMismatchByteK = 200; // k/2 bytes that break the halved relation
constexpr int64_t kNumGroup = 8;        // kLogicalK / 64 scale groups
constexpr int64_t kHalvedNumGroup = 4;  // group count of a genuinely halved logical k (256 / 64)
constexpr int64_t kGroupSize = 32;
constexpr int64_t kFp16Out = 1;
constexpr int64_t kScalePair = 2; // trailing pair dim of the MX scale layouts
const vector<int64_t> kPermX1 = {1, 0, 2};
const vector<int64_t> kPermX2PackedN = {0, 1, 2};
const vector<int64_t> kPermX2PackedK = {0, 2, 1};
const vector<int64_t> kPermY = {1, 0, 2};

// pass case: MXFP4 x2 in FRACTAL_NZ with byte-count shape (torchair relabel path), perm_x2 = [0, 1, 2].
// The packed axis is the given x2 last dim (n); x1 arrives with the logical fp4 shape and x2Scale
// carries the logical n, so the k/n checks and the output shape must use the restored logical values.
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzByteBasisPerm012)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalK, kByteN};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kNumGroup, kLogicalN, kScalePair};
    gert::Shape expect_output_shape = {kM, kBatch, kLogicalN};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedN)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// pass case: MXFP4 x2 in FRACTAL_NZ with byte-count shape, perm_x2 = [0, 2, 1].
// The packed axis is the given x2 last dim (k); x1's logical k cross-checks the halved relation.
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzByteBasisPerm021)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalN, kByteK};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kLogicalN, kNumGroup, kScalePair};
    gert::Shape expect_output_shape = {kM, kBatch, kLogicalN};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// pass case: MXFP4 x2 in FRACTAL_NZ with logical shapes (aclnn WeightNz eager basis) must NOT be
// doubled - the halved relation does not hold, so the restore path stays inactive.
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzLogicalBasisNoDouble)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalK, kLogicalN};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kNumGroup, kLogicalN, kScalePair};
    gert::Shape expect_output_shape = {kM, kBatch, kLogicalN};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedN)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// fail case: MXFP4 x2 in FRACTAL_NZ whose byte-count k does not satisfy the halved relation
// (kX2 * 2 != kX1) must still be rejected by the k-axis check - the tolerance must not over-accept.
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzByteBasisKMismatch)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalN, kMismatchByteK};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kLogicalN, kNumGroup, kScalePair};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// REV-003 (PR #17247 P3) negative: MXFP4 x2 in FRACTAL_NZ with perm_x2 = [0, 1, 2] but a malformed
// 2-D x2Scale (no dim 2). The n-slot restore must skip the x2Scale read instead of indexing out of
// bounds; the call returns normally with n left at its byte count (the malformed scale is rejected
// downstream by the tiling CheckScale / CheckMxScaleDim path).
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzX2ScaleDim2SkipsRestore)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalK, kByteN};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kLogicalN};
    gert::Shape expect_output_shape = {kM, kBatch, kByteN};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedN)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expect_output_shape));
}

// REV-003 / REV-004 negative: perm_x2 = [0, 2, 1] (k slot) with a malformed 2-D x2Scale. The
// k-slot restore now requires the x2Scale group cross-check (REV-004); the bounds-checked read
// finds no dim 2, so the restore is skipped and the existing K-axis check rejects the call - no
// out-of-bounds x2Scale read, and the behaviour matches the tiling side (which also rejects).
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzX2ScaleDim2Perm021KNotRestored)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalN, kByteK};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kLogicalN};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// REV-004 (CHG-004, PR #17247) negative: a genuinely halved LOGICAL k must not be restored by
// InferShape. x1 k = 512 but x2 carries 256 logical fp4 weights (x2Scale group dim = 4, i.e.
// 256 / 64). The halved relation kX2 * 2 == kX1 holds, but the x2Scale group cross-check (group
// dim must equal CeilDiv(CeilDiv(kX1, 32), 2) = 8) fails, so the k slot stays at 256 and the
// existing K-axis check rejects the call. Same input as the tiling-side negative
// TilingAdvancedMxfp4NzTrulyHalvedLogicalKRejected - InferShape and tiling now agree.
TEST_F(TransposeQuantBatchMatMulInferShape, Mxfp4NzTrulyHalvedLogicalKRejected)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    gert::Shape x1_shape = {kM, kBatch, kLogicalK};
    gert::Shape x2_shape = {kBatch, kLogicalN, kByteK};
    gert::Shape x1_scale_shape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2_scale_shape = {kBatch, kLogicalN, kHalvedNumGroup, kScalePair};

    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1_shape, &x2_shape, nullptr, &x1_scale_shape, &x2_scale_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

constexpr int64_t kNzN0 = 16;
constexpr int64_t kNzK0Bytes = 32;
constexpr int64_t kNzDoublingN = 256;

// ==== CROSS-CHECK (rebase 9fa952a22, assignment #010): upstream 5-D NZ fold vs our 3-D byte-basis restore ====
// X1 (documented out-of-scope gap, NOT our fix's scope): a 5-D fp4x2 NZ storage {b, n1, k1, n0, k0} reaches the
// upstream fold (x2DimNum != 3), which yields {b, k1*k0, n1*n0} with k0 in STORAGE UNITS (bytes for fp4x2),
// i.e. k = 256 for a logical 512. The main K-axis check compares that byte count against x1's logical k = 512 and
// rejects cleanly; our byte-basis restore only touches the packed slot of a 3-D given shape (permX2 maps the packed
// dim to dim 1 / dim 2), so it does not fire here. GRAPH_FAILED, no crash, no mis-restore. The fp4 5-D storage path
// itself is an upstream coverage gap (upstream UT only covers 1-byte dtypes) - reported to the coordinator.
TEST_F(TransposeQuantBatchMatMulInferShape, CrossCheckFiveDimFp4NzRejectedByKAxis)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    constexpr int64_t kNzN1 = 8;
    constexpr int64_t kNzK1Bytes = 8;
    gert::Shape x1Shape = {kM, kBatch, kLogicalK};
    gert::Shape x2Shape = {kBatch, kNzN1, kNzK1Bytes, kNzN0, kNzK0Bytes}; // {batch, n1=8, k1=8, n0=16, k0=32 bytes}
    gert::Shape x1ScaleShape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2ScaleShape = {kBatch, kNumGroup, kLogicalN, kScalePair};
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedN)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// X2 (negative): 5-D fp4 NZ storage where x2Scale group dim does NOT agree (genuinely halved logical k in 5-D form:
// k1*k0 = 128 bytes = 256 logical fp4, x2Scale group=4) -> fold gives kX2=128?? use k1=4,k0=32 -> 128 bytes,
// kX1 = 512 -> 128*2 != 512 -> no restore -> K-axis check fails cleanly. (Upstream fold + our guard both intact.)
TEST_F(TransposeQuantBatchMatMulInferShape, CrossCheckFiveDimFp4NzMismatchRejected)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    constexpr int64_t kNzN1 = 8;
    constexpr int64_t kNzK1Bytes = 4;
    gert::Shape x1Shape = {kM, kBatch, kLogicalK};
    gert::Shape x2Shape = {kBatch, kNzN1, kNzK1Bytes, kNzN0, kNzK0Bytes}; // k1*k0 = 128 bytes -> 128*2 = 256 != 512
    gert::Shape x1ScaleShape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2ScaleShape = {kBatch, kLogicalN, kHalvedNumGroup, kScalePair};
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// REV-010 (CHG-009, PR #17247) / REV-011 fix: 5-D fp4x2 NZ storage + permX2 = [0, 2, 1] crafted so that the
// upstream fold (c364915919) yields {B, K, N} with N = 256, perm021 moves N to dim 1, N * 2 == kX1 (512)
// AND the x2Scale group slot agrees (8 == CeilDiv(CeilDiv(512, 32), 2)). The byte-basis restore must
// only fire for a 3-D ORIGINAL x2 (x2DimNum == 3), mirroring the tiling GetX2LogicalOriginShape entry
// guard; the folded 5-D input is therefore NOT mis-restored and InferShape rejects it cleanly
// (GRAPH_FAILED), consistent with the tiling verdict.
TEST_F(TransposeQuantBatchMatMulInferShape, CrossCheckFiveDimFp4NzPerm021NDoublingRejected)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    constexpr int64_t kNzN1 = 16;
    constexpr int64_t kNzK1Bytes = 8;
    gert::Shape x1Shape = {kM, kBatch, kLogicalK};
    // {b, n1 = 16, k1 = 8, n0 = 16, k0 = 32}: N = n1 * n0 = 256, K = k1 * k0 = 256 bytes.
    gert::Shape x2Shape = {kBatch, kNzN1, kNzK1Bytes, kNzN0, kNzK0Bytes};
    gert::Shape x1ScaleShape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2ScaleShape = {kBatch, kNzDoublingN, kNumGroup,
                                kScalePair}; // perm021 layout {b, n, G, 2}; slot 2 = G = 8 agrees
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// REV-010 companion: the same crafted 5-D input is also rejected at the InferShape level when the
// x2Scale group slot does NOT agree (G = 4), confirming both the N-must-not-double guard and the
// cross-check hold on the 5-D + perm021 path.
TEST_F(TransposeQuantBatchMatMulInferShape, CrossCheckFiveDimFp4NzPerm021NDoublingScaleMismatchRejected)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = kAiCoreCnt;
    platformInfo.str_info.short_soc_version = "dav3510";
    optiCompilationInfo.soc_version = "dav3510";
    fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeQuantBatchMatMul")->infer_shape;
    constexpr int64_t kNzN1 = 16;
    constexpr int64_t kNzK1Bytes = 8;
    gert::Shape x1Shape = {kM, kBatch, kLogicalK};
    gert::Shape x2Shape = {kBatch, kNzN1, kNzK1Bytes, kNzN0, kNzK0Bytes};
    gert::Shape x1ScaleShape = {kM, kBatch, kNumGroup, kScalePair};
    gert::Shape x2ScaleShape = {kBatch, kNzDoublingN, kHalvedNumGroup, kScalePair}; // G = 4 disagrees with kX1 = 512
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(kFp16Out)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(kGroupSize)},
                                  {"perm_x1", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX1)},
                                  {"perm_x2", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermX2PackedK)},
                                  {"perm_y", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(kPermY)},
                                  {"batch_split_factor", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .NodeInputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

} // namespace
