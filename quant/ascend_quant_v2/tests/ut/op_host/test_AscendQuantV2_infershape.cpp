/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "base/err_mgr.h"
#include "../../../op_graph/ascend_quant_v2_proto.h"

using namespace ge;
using namespace op;

class AscendQuantV2Proto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendQuantV2Proto SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AscendQuantV2Proto TearDown" << std::endl; }
};

TEST_F(AscendQuantV2Proto, AscendQuantV2_proto_0)
{
    // set input info
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendQuantV2")->infer_shape;

    gert::StorageShape xShape = {{-1, 64}, {}};
    gert::StorageShape sShape = {{64}, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"sqrt_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("round")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .InputShapes({&xShape, &sShape, &sShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), "[-1, 64]");
}

TEST_F(AscendQuantV2Proto, AscendQuantV2_infer_datatype_dst_type_missing_ez9999)
{
    // InferDataType 阶段 dst_type 属性缺失属框架契约失败(注册表中为带默认值的可选属性),
    // 走 OP_LOGE 自带的 EZ9999 内部错误码, 不占用用户错误码段(EZ1014 注册项缺 Possible
    // Cause/Symptom, 用户无法闭环)。
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendQuantV2")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages(); // 清除上一用例残留捕获

    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_INT8;
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("AscendQuantV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&xDtype, &xDtype, &xDtype})
                      .OutputDataTypes({&yDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_FAILED);

    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_FALSE(errors.empty());
    bool hasEz9999 = false;
    for (const auto& e : errors) {
        if (e.error_id != nullptr && std::string(e.error_id.get()) == "EZ9999") {
            hasEz9999 = true;
        }
    }
    EXPECT_TRUE(hasEz9999);
}
