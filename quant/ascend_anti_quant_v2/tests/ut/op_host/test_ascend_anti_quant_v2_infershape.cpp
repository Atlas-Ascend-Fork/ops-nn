/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <string>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "../../../op_graph/ascend_anti_quant_v2_proto.h"
#include "../../../op_host/ascend_anti_quant_v2_def.cpp"

using namespace ge;
using namespace op;

class AscendAntiQuantV2Proto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendAntiQuantV2Proto SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AscendAntiQuantV2Proto TearDown" << std::endl; }
};

TEST_F(AscendAntiQuantV2Proto, AscendAntiQuantV2_proto_0)
{
    // set input info
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendAntiQuantV2")->infer_shape;

    gert::StorageShape xShape = {{1, 64}, {}};
    gert::StorageShape sShape = {{64}, {}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_HIFLOAT8, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"sqrt_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .InputShapes({&xShape, &sShape, &sShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), "[1, 64]");
}

namespace {
ge::graphStatus RunInferDataType(bool includeDstType, int64_t dstTypeValue, ge::DataType& outDtype)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendAntiQuantV2");
    if (impl == nullptr || impl->infer_datatype == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType xDtype = ge::DT_INT8;
    ge::DataType scaleDtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_FLOAT16;
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    if (includeDstType) {
        attrs.emplace_back("dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstTypeValue));
        attrs.emplace_back("sqrt_mode", Ops::NN::AnyValue::CreateFrom<bool>(false));
    }
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(3)
                      .NodeIoNum(3, 1)
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&xDtype, &scaleDtype, &scaleDtype})
                      .OutputDataTypes({&yDtype})
                      .NodeAttrs(attrs)
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    const ge::graphStatus ret = impl->infer_datatype(context);
    if (ret == ge::GRAPH_SUCCESS) {
        outDtype = context->GetOutputDataType(0);
    }
    return ret;
}
} // namespace

TEST_F(AscendAntiQuantV2Proto, AscendAntiQuantV2_infer_dtype_missing_dst_type_uses_default)
{
    ge::DataType outDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(false, 0, outDtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtype, ge::DT_FLOAT16);
}

TEST_F(AscendAntiQuantV2Proto, AscendAntiQuantV2_infer_dtype_explicit_dst_type_is_honored)
{
    ge::DataType outDtype = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(true, static_cast<int64_t>(ge::DT_BF16), outDtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtype, ge::DT_BF16);
}

TEST_F(AscendAntiQuantV2Proto, AscendAntiQuantV2_infer_shape_missing_output_returns_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AscendAntiQuantV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape xShape = {{1, 64}, {}};
    gert::StorageShape sShape = {{64}, {}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .NodeInputTd(0, ge::DT_INT8, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .InputShapes({&xShape, &sShape, &sShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

// ------------------ op_def 注册 ------------------
// 适配原则：ascend960pr(DAV_9202) 与 ascend960dt(DAV_9201) 使用同款 AICore 配置
namespace {
bool HasSocConfig(ops::OpAICoreDef& aicore, const char* soc)
{
    return aicore.GetAICoreConfigs().find(ge::AscendString(soc)) != aicore.GetAICoreConfigs().end();
}
} // namespace

class AscendAntiQuantV2DefTest : public testing::Test {
protected:
    ops::AscendAntiQuantV2 def{"AscendAntiQuantV2"};
};

TEST_F(AscendAntiQuantV2DefTest, RegistersAscend960PrConfig)
{
    EXPECT_TRUE(HasSocConfig(def.AICore(), "ascend950"));
    EXPECT_TRUE(HasSocConfig(def.AICore(), "ascend960dt"));
    EXPECT_TRUE(HasSocConfig(def.AICore(), "ascend960pr"));
}

// ascend960pr 配置的扩展信息（如 opFile.value）应与 ascend960dt 一致
TEST_F(AscendAntiQuantV2DefTest, Ascend960PrConfigSameAsAscend960Dt)
{
    auto& configs = def.AICore().GetAICoreConfigs();
    ASSERT_NE(configs.find(ge::AscendString("ascend960dt")), configs.end());
    ASSERT_NE(configs.find(ge::AscendString("ascend960pr")), configs.end());
    const bool sameCfgInfo = configs.at(ge::AscendString("ascend960pr")).GetCfgInfo() ==
                             configs.at(ge::AscendString("ascend960dt")).GetCfgInfo();
    EXPECT_TRUE(sameCfgInfo);
}
