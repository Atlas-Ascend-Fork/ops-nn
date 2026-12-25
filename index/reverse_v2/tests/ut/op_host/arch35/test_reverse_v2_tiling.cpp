/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_reverse_v2_tiling.cpp
 * \brief ReverseV2 arch35 Tiling 错误码负向单元测试
 *
 * 覆盖外部参数错误及内部平台资源异常的首报：
 *   - axes 非 const 输入            -> EZ0026 (GetAxisToReverseRunInfo, reverse_v2_tiling.cpp)
 *   - 空 tensor（含0维）           -> EZ0009 (Tiling4ReverseV2)
 *   - TilingParse 平台核数为 0     -> EZ9999 (TilingPrepareReverseV2ForAscendC, regbase 分支)
 *   - TilingParse 平台 UB 为 0     -> EZ9999 (TilingPrepareReverseV2ForAscendC, regbase 分支)
 *   - compile info 缺 dtype_rate   -> EZ0020 (TilingPrepare4ReverseV2, legacy 分支)
 *   - axes 含重复维度              -> EZ0026 (ReverseV2Tiling::GetShapeAttrsInfo, regbase 分支)
 *   - axes 数量超过 input 维度数    -> EZ0026 (ReverseV2Tiling::GetShapeAttrsInfo, regbase 分支)
 *   - compile info json 为空指针   -> EZ9999 内部码 (TilingPrepare4ReverseV2, legacy 分支)
 *
 * 断言口径：公开返回值（GRAPH_FAILED）+ ErrorManager 正式首报码（GetRawErrorMessages）
 *          + 消息关键内容 + 同一路径首错唯一（仅 1 条上报）。
 */

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "log/log.h"
#include "base/err_msg.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "tiling_context_faker.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/runtime_tensor.h"
#include "platform/platform_infos_def.h"
#include <map>
#include <new>
#include <utility>
#include "../../../../op_host/arch35/reverse_v2_tiling.h"
#include "../../../../op_host/arch35/reverse_v2_tiling_arch35.h"

using namespace ge;
using namespace optiling;
using namespace std;

// 断言辅助：读取/清空当前线程 ErrorManager 原始上报（读取即清空）
static vector<error_message::ErrorItem> PopRawErrorMessages()
{
    return ErrorManager::GetInstance().GetRawErrorMessages();
}

static void ClearRawErrorMessages() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

static void DumpRawErrorMessages(const vector<error_message::ErrorItem>& items)
{
    for (const auto& item : items) {
        cout << "[ut-dump] error_id=" << item.error_id << " message=" << item.error_message << endl;
    }
}

class ReverseV2ErrCodeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReverseV2ErrCodeTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReverseV2ErrCodeTiling TearDown" << std::endl; }
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   vector<pair<size_t, unique_ptr<uint8_t[]>>>& const_tensors)
{
    unique_ptr<uint8_t[]> input_tensor_holder = unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},         // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype,                              // dtype
                        nullptr);
    memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

// axes 为非 const tensor（GetAddr 为空且 shape 非空）：推荐码 EZ0026（13419）
TEST_F(ReverseV2ErrCodeTiling, test_tiling_axes_not_const)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{100, 100}, {100, 100}};
    gert::StorageShape axes = {{1}, {1}};
    gert::StorageShape y = {{100, 100}, {100, 100}};
    // 不给 axes 注入 ConstInput 数据 -> GetAddr() 为空且 shape 非空 -> IsConstTensor 为 false
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &axes})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一，无内部泛化码残留
    EXPECT_EQ(errs[0].error_id, "EZ0026");
    EXPECT_NE(errs[0].error_message.find("axes"), string::npos);
    EXPECT_NE(errs[0].error_message.find("const"), string::npos);
}

// x 含 0 维（空 tensor）：推荐码 EZ0009（13424）
TEST_F(ReverseV2ErrCodeTiling, test_tiling_empty_tensor)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{100, 0}, {100, 0}}; // 含 0 维
    gert::StorageShape axes = {{1}, {1}};
    gert::StorageShape y = {{100, 0}, {100, 0}};
    int32_t axes_value[] = {0};
    vector<pair<size_t, unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput(1, DT_INT32, axes_value, 1, const_tensors); // axes 必须为 const 才能越过 axes 检查
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &axes})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(const_tensors)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_EQ(errs[0].error_id, "EZ0009");
    EXPECT_NE(errs[0].error_message.find("x"), string::npos);
    EXPECT_NE(errs[0].error_message.find("empty"), string::npos);
}

// The RegBase platform core count must be positive.
TEST_F(ReverseV2ErrCodeTiling, test_tiling_parse_regbase_core_num_zero)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    char compile_json[] = "{}";
    auto parse_holder = gert::TilingParseContextFaker()
                            .SetOpType(op_type)
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_json), reinterpret_cast<void*>(&platform_info)})
                            .Outputs({&compile_info})
                            .Build();
    gert::TilingParseContext* parse_context = parse_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parse_context, nullptr);
    ASSERT_TRUE(parse_context->GetPlatformInfo()->Init());
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // regbase 分支：version.NpuArch = 3510（DAV_3510 属 regbase 集合）
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    parse_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(parse_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL);
    EXPECT_EQ(errs[0].error_id, "EZ9999");
    EXPECT_NE(errs[0].error_message.find("positive platform AIV core count, but got 0"), string::npos);
}

// The RegBase platform UB size must be positive.
TEST_F(ReverseV2ErrCodeTiling, test_tiling_parse_regbase_ub_size_zero)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    char compile_json[] = "{}";
    auto parse_holder = gert::TilingParseContextFaker()
                            .SetOpType(op_type)
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_json), reinterpret_cast<void*>(&platform_info)})
                            .Outputs({&compile_info})
                            .Build();
    gert::TilingParseContext* parse_context = parse_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parse_context, nullptr);
    ASSERT_TRUE(parse_context->GetPlatformInfo()->Init());
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    parse_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(parse_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL);
    EXPECT_EQ(errs[0].error_id, "EZ9999");
    EXPECT_NE(errs[0].error_message.find("positive platform UB size, but got 0 bytes"), string::npos);
}

// legacy 分支：compile info vars 缺 dtype_rate：推荐码 EZ0020（13436）
TEST_F(ReverseV2ErrCodeTiling, test_tiling_parse_dtype_rate_missing)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 32, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    // vars 不含 dtype_rate，但含前置键（max_elements / max_elements_last_large_size），
    // 确保失败点恰好落在 dtype_rate 行（13436）而不是更早的保留行
    char compile_json[] =
        R"({"vars": {"core_num": 32, "max_elements": 2048, "max_elements_last_large_size": 1024, "topk_threshold": 64, "is_vconcat": 0}})";
    auto parse_holder = gert::TilingParseContextFaker()
                            .SetOpType(op_type)
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_json), reinterpret_cast<void*>(&platform_info)})
                            .Outputs({&compile_info})
                            .Build();
    gert::TilingParseContext* parse_context = parse_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parse_context, nullptr);
    ASSERT_TRUE(parse_context->GetPlatformInfo()->Init());
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // 不设置 version -> 非 regbase -> 走 legacy 分支

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(parse_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL);
    EXPECT_EQ(errs[0].error_id, "EZ0020");
    EXPECT_NE(errs[0].error_message.find("x"), string::npos);
    EXPECT_NE(errs[0].error_message.find("dtype_rate"), string::npos);
}

// axes 含重复维度（归一化后为 {1, 1}）：regbase 分支 ReverseV2Tiling::GetShapeAttrsInfo 的重复 axis 校验
// 以 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON 首报唯一 EZ0026，incorrect_value 为实际 axis 列表 "[1, 1]"
TEST_F(ReverseV2ErrCodeTiling, test_tiling_duplicate_axes)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // 平台 "version" 资源携带 NpuArch=3510（Regbase），使 Tiling4ReverseV2 分发到 arch35 regbase 实现
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{4, 4}, {4, 4}};
    gert::StorageShape axes = {{2}, {2}};
    gert::StorageShape y = {{4, 4}, {4, 4}};
    int32_t axes_value[] = {1, 1}; // 同一维度被反转两次
    vector<pair<size_t, unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput(1, DT_INT32, axes_value, 2, const_tensors);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &axes})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(const_tensors)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_EQ(errs[0].error_id, "EZ0026");
    EXPECT_NE(errs[0].error_message.find("axis"), string::npos);
    EXPECT_NE(errs[0].error_message.find("[1, 1]"), string::npos); // incorrect_value 为实际 axis 列表
    EXPECT_NE(errs[0].error_message.find("duplicated"), string::npos);
}

static void ExpectRegbaseTiling(std::vector<int32_t> values, const char* expectedMessage, const char* expectedCode,
                                int64_t ubSize = 196608, int64_t coreCount = 48, size_t tilingCapacity = 4096,
                                bool tensorMove = false, bool axisIs1D = true)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // 平台 "version" 资源携带 NpuArch=3510（Regbase），使 Tiling4ReverseV2 分发到 arch35 regbase 实现
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    ReverseV2CompileInfo compile_info;
    compile_info.ubSize = ubSize;
    compile_info.totalCoreNum = coreCount;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(tilingCapacity);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    const auto rows = tensorMove ? 1 : 4;
    gert::StorageShape x = {{rows, 4}, {rows, 4}};
    const int64_t axisCount = static_cast<int64_t>(values.size());
    gert::StorageShape axes = axisIs1D ? gert::StorageShape{{axisCount}, {axisCount}} :
                                         gert::StorageShape{{1, axisCount}, {1, axisCount}};
    gert::StorageShape y = x;
    vector<pair<size_t, unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput(1, DT_INT32, values.data(), axisCount, const_tensors);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &axes})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(const_tensors)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    ClearRawErrorMessages();
    if (expectedCode == nullptr) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling_context->GetTilingKey(), 2000U);
        EXPECT_GT(tiling_context->GetBlockDim(), 0U);
        EXPECT_GT(tiling_context->GetRawTilingData()->GetDataSize(), 0U);
        EXPECT_TRUE(PopRawErrorMessages().empty());
        return;
    }
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_EQ(errs[0].error_id, expectedCode);
    EXPECT_NE(errs[0].error_message.find(expectedMessage), string::npos);
}

TEST_F(ReverseV2ErrCodeTiling, test_tiling_axes_num_exceeds_input_dim_num)
{
    ExpectRegbaseTiling({0, 1, 5}, "input shape dim num 2", "EZ0026");
}

TEST_F(ReverseV2ErrCodeTiling, reports_axis_value_outside_input_rank)
{
    ExpectRegbaseTiling({2}, "2", "EZ0026");
    ExpectRegbaseTiling({-3}, "-3", "EZ0026");
}

TEST_F(ReverseV2ErrCodeTiling, reports_invalid_axis_rank)
{
    ExpectRegbaseTiling({0}, "axis dim num must be 1D", "EZ0012", 196608, 48, 4096, false, false);
}

TEST_F(ReverseV2ErrCodeTiling, reports_invalid_platform_resources_and_short_tiling_buffer)
{
    ExpectRegbaseTiling({0}, "positive AIV core count", "EZ9999", 196608, 0);
    ExpectRegbaseTiling({0}, "tiling reserve", "EZ9999", 128);
    ExpectRegbaseTiling({0}, "buffer capacity is 1 bytes", "EZ9999", 196608, 48, 1);
    ExpectRegbaseTiling({0}, "TensorMove needs positive AIV core count", "EZ9999", 196608, 0, 4096, true);
}

TEST_F(ReverseV2ErrCodeTiling, singleton_axis_serializes_tensor_move_tiling)
{
    ExpectRegbaseTiling({0}, nullptr, nullptr, 196608, 48, 4096, true);
}

// legacy 分支：compile info json 为空指针属于框架失败，按内部码 EZ9999 上报（TilingPrepare4ReverseV2）
TEST_F(ReverseV2ErrCodeTiling, test_tiling_parse_compile_json_nullptr)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 32, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    char compile_json[] = "{}";
    auto parse_holder = gert::TilingParseContextFaker()
                            .SetOpType(op_type)
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_json), reinterpret_cast<void*>(&platform_info)})
                            .Outputs({&compile_info})
                            .Build();
    gert::TilingParseContext* parse_context = parse_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parse_context, nullptr);
    // 置空 compile info json 的输入指针 -> GetCompiledJson() 返回 nullptr
    parse_context->GetContext()->values[0] = nullptr;
    ASSERT_TRUE(parse_context->GetPlatformInfo()->Init());
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // 不设置 version -> 非 regbase -> 走 legacy 分支

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(parse_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一：根因层上报内部码，外层仅日志透传
    EXPECT_EQ(errs[0].error_id, "EZ9999");
    EXPECT_NE(errs[0].error_message.find("compile info"), string::npos);
}

namespace optiling {
int64_t GetRemainder(int64_t uValue, int64_t dValue);
std::vector<int64_t> MergeInputShape(const std::vector<int64_t>& shapeVec, const std::vector<int64_t>& dims);
int64_t GetParam(const std::vector<int64_t>& shapeVec, int64_t dim);
std::vector<int64_t> MergeDims(const std::vector<int64_t>& dims);
} // namespace optiling

namespace {

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

constexpr uint64_t TILING_DATA_CAPACITY = 4096U;
constexpr int64_t CORE_NUM_ARCH35 = 48;
constexpr int64_t DEFAULT_PLATFORM_UB_SIZE = 196608;
constexpr int64_t UB_SIZE_ARCH35 = 187392;

const char* const COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 48, "version": "Ascend950"}
})";

template <typename T>
void AddConstInput(size_t constIndex, ge::DataType dtype, const std::vector<T>& values,
                   vector<pair<size_t, unique_ptr<uint8_t[]>>>& constTensors)
{
    const int64_t dataSize = static_cast<int64_t>(values.size());
    const size_t allocSize = sizeof(gert::Tensor) + sizeof(T) * static_cast<size_t>(dataSize > 0 ? dataSize : 1);
    auto holder = std::make_unique<uint8_t[]>(allocSize);
    auto* inputTensor = new (holder.get())
        gert::Tensor({{dataSize}, {dataSize}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, dtype, nullptr);
    auto* tensorData = static_cast<T*>(static_cast<void*>(holder.get() + sizeof(gert::Tensor)));
    for (int64_t i = 0; i < dataSize; ++i) {
        new (tensorData + i) T(values[static_cast<size_t>(i)]);
    }
    inputTensor->SetData(gert::TensorData{tensorData});
    constTensors.emplace_back(constIndex, std::move(holder));
}

struct TilingRunResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
};

TilingRunResult RunReverseV2Tiling(const std::vector<int64_t>& xDims, const std::vector<int64_t>& axes,
                                   ge::DataType axisDtype, bool regbase, const ReverseV2CompileInfo& compileInfo,
                                   ge::DataType xDtype = ge::DT_FLOAT16, bool axesConst = true)
{
    TilingRunResult result;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING, socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    if (!platformInfo.Init()) {
        return result;
    }

    std::string opType("ReverseV2");
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (impl == nullptr || impl->tiling == nullptr) {
        return result;
    }
    auto tilingFunc = impl->tiling;

    auto tilingData = gert::TilingData::CreateCap(TILING_DATA_CAPACITY);
    EXPECT_NE(tilingData, nullptr);
    if (tilingData == nullptr) {
        return result;
    }
    gert::ContinuousVector workspaceVector;
    workspaceVector.Init(1);

    gert::StorageShape x = MakeStorageShape(xDims);
    gert::StorageShape axisShape = MakeStorageShape({static_cast<int64_t>(axes.size())});
    gert::StorageShape y = x;

    vector<pair<size_t, unique_ptr<uint8_t[]>>> constTensors;
    if (axesConst) {
        if (axisDtype == ge::DT_INT64) {
            AddConstInput<int64_t>(1, axisDtype, axes, constTensors);
        } else if (axisDtype == ge::DT_INT32) {
            vector<int32_t> axesInt32;
            axesInt32.reserve(axes.size());
            for (int64_t value : axes) {
                axesInt32.push_back(static_cast<int32_t>(value));
            }
            AddConstInput<int32_t>(1, axisDtype, axesInt32, constTensors);
        } else {
            vector<float> axesFloat(axes.size(), 0.0F);
            AddConstInput<float>(1, axisDtype, axesFloat, constTensors);
        }
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &axisShape})
                      .OutputShapes({&y})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, axisDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(constTensors)
                      .TilingData(tilingData.get())
                      .Workspace(&workspaceVector)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return result;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (regbase) {
        map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
        tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    }

    result.status = tilingFunc(tilingContext);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = tilingContext->GetTilingKey();
        result.blockDim = tilingContext->GetBlockDim();
    }
    return result;
}

ReverseV2CompileInfo MakeLegacyCompileInfo(int64_t coreNum = CORE_NUM_ARCH35, int64_t maxElements = 2048,
                                           int64_t maxLargeSize = 1024, int64_t dtypeRate = 1,
                                           int64_t topkThreshold = 64, int64_t isVconcat = 0)
{
    ReverseV2CompileInfo info{};
    info.core_num = coreNum;
    info.max_elements = maxElements;
    info.max_elements_last_large_size = maxLargeSize;
    info.dtype_rate = dtypeRate;
    info.topk_threshold = topkThreshold;
    info.is_vconcat = isVconcat;
    return info;
}

ReverseV2CompileInfo MakeRegbaseCompileInfo(int64_t totalCoreNum = CORE_NUM_ARCH35,
                                            int64_t ubSize = DEFAULT_PLATFORM_UB_SIZE)
{
    ReverseV2CompileInfo info{};
    info.totalCoreNum = totalCoreNum;
    info.ubSize = ubSize;
    return info;
}

ge::graphStatus RunTilingParse(const std::string& compileJson)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING, socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    if (!platformInfo.Init()) {
        return ge::GRAPH_FAILED;
    }
    ReverseV2CompileInfo compileInfo{};

    std::string opType("ReverseV2");
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (impl == nullptr || impl->tiling_parse == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingParseFunc = impl->tiling_parse;

    std::vector<char> jsonBuffer(compileJson.begin(), compileJson.end());
    jsonBuffer.push_back('\0');
    auto parseHolder = gert::TilingParseContextFaker()
                           .SetOpType(opType)
                           .KernelIONum(2, 1)
                           .Inputs({jsonBuffer.data(), &platformInfo})
                           .Outputs({&compileInfo})
                           .Build();
    gert::TilingParseContext* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    parseContext->GetPlatformInfo()->Init();
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return tilingParseFunc(parseContext);
}

class ReverseV2ExtraTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReverseV2ExtraTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReverseV2ExtraTiling TearDown" << std::endl; }
};

TEST_F(ReverseV2ExtraTiling, direct_helper_functions)
{
    EXPECT_EQ(optiling::GetRemainder(7, 0), 7);
    EXPECT_EQ(optiling::GetRemainder(7, 2), 1);
    EXPECT_TRUE(optiling::MergeInputShape({}, {}).empty());
    EXPECT_EQ(optiling::MergeInputShape({2, 3, 4}, {0, 1}), (vector<int64_t>{6, 4}));
    EXPECT_EQ(optiling::MergeInputShape({2, 3, 4}, {1, 2}), (vector<int64_t>{2, 12}));
    EXPECT_EQ(optiling::GetParam({2, 3, 4}, 0), 12);
    EXPECT_EQ(optiling::GetParam({2, 3, 4}, 2), 1);
    EXPECT_TRUE(optiling::MergeDims({}).empty());
    EXPECT_EQ(optiling::MergeDims({0, 1, 3}), (vector<int64_t>{0, 2}));
    EXPECT_EQ(optiling::MergeDims({2}), (vector<int64_t>{2}));
}

TEST_F(ReverseV2ExtraTiling, direct_non_reversed_dims_empty_shape)
{
    ReverseV2Tiling tiling(nullptr);
    tiling.reversedDims_ = {2, 3};
    auto result = tiling.GetNonReversedDims({}, {}, true);
    EXPECT_EQ(result, (vector<int64_t>{2, 3}));
    auto result2 = tiling.GetNonReversedDims({4, 5, 6}, {1}, false);
    EXPECT_EQ(result2, (vector<int64_t>{0, 2}));
}

TEST_F(ReverseV2ExtraTiling, direct_simd_tiling_branches)
{
    ReverseV2Tiling tiling1(nullptr);
    tiling1.ubSize_ = UB_SIZE_ARCH35;
    tiling1.totalCoreNum_ = CORE_NUM_ARCH35;
    tiling1.dtypeSize_ = 2;
    tiling1.inputShape_ = {4, 8, 65536};
    tiling1.reversedDims_ = {0};
    tiling1.DoSimdTiling();
    EXPECT_TRUE(tiling1.isSimd_);
    EXPECT_EQ(tiling1.dim0Reversed_, 1);
    EXPECT_EQ(tiling1.splitDim_, 2);
    EXPECT_EQ(tiling1.splitDimReversed_, 1);
    EXPECT_EQ(tiling1.usedCoreNum_, 48);
    EXPECT_EQ(tiling1.loopStride_[0], 24);
    EXPECT_EQ(tiling1.loopStride_[1], 3);

    ReverseV2Tiling tiling2(nullptr);
    tiling2.ubSize_ = UB_SIZE_ARCH35;
    tiling2.totalCoreNum_ = CORE_NUM_ARCH35;
    tiling2.dtypeSize_ = 2;
    tiling2.inputShape_ = {4, 8, 64};
    tiling2.reversedDims_ = {1};
    tiling2.DoSimdTiling();
    EXPECT_TRUE(tiling2.isSimd_);
    EXPECT_EQ(tiling2.dim0Reversed_, 0);
    EXPECT_EQ(tiling2.splitDim_, 0);
    EXPECT_EQ(tiling2.splitDimReversed_, 0);

    ReverseV2Tiling tiling3(nullptr);
    tiling3.ubSize_ = UB_SIZE_ARCH35;
    tiling3.totalCoreNum_ = 16;
    tiling3.dtypeSize_ = 2;
    tiling3.inputShape_ = {4, 8, 8192};
    tiling3.reversedDims_ = {1};
    tiling3.DoSimdTiling();
    EXPECT_TRUE(tiling3.isSimd_);
    EXPECT_EQ(tiling3.dim0Reversed_, 0);
    EXPECT_EQ(tiling3.splitDim_, 1);
    EXPECT_EQ(tiling3.splitDimReversed_, 1);
}

TEST_F(ReverseV2ExtraTiling, direct_simd_early_exit)
{
    ReverseV2Tiling tiling(nullptr);
    tiling.dtypeSize_ = 2;
    tiling.inputShape_ = {4};
    tiling.reversedDims_ = {0};
    tiling.DoSimdTiling();
    EXPECT_FALSE(tiling.isSimd_);
}

TEST_F(ReverseV2ExtraTiling, regbase_success_non_simd_single_dim)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({4}, {0}, ge::DT_INT32, true, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1101U);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, regbase_success_non_simd_reversed_last)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {1}, ge::DT_INT32, true, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, regbase_success_simd)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({4, 4, 64}, {1}, ge::DT_INT32, true, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 10001U);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, regbase_success_tensor_move_large_numel)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({1, 49152}, {0}, ge::DT_INT32, true, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2000U);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, regbase_rejects_rank_above_eight)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({2, 2, 2, 2, 2, 2, 2, 2, 2}, {0}, ge::DT_INT32, true, info);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, regbase_rejects_invalid_dtype_size)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {0}, ge::DT_INT32, true, info, ge::DT_UNDEFINED);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, regbase_success_int64_axes)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {1}, ge::DT_INT64, true, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, regbase_rejects_invalid_axis_dtype)
{
    auto info = MakeRegbaseCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {0}, ge::DT_FLOAT, true, info);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, legacy_success_basic)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({16, 4}, {0}, ge::DT_INT32, false, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, legacy_success_int64_axes)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {0}, ge::DT_INT64, false, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, legacy_rejects_axes_num_exceeds_rank)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {0, 1, 2}, ge::DT_INT32, false, info);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, legacy_rejects_invalid_axis_value)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {5}, ge::DT_INT32, false, info);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, legacy_rejects_duplicate_axis)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {1, 1}, ge::DT_INT32, false, info);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, legacy_rejects_invalid_axis_dtype)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({4, 4}, {0}, ge::DT_FLOAT, false, info);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, legacy_tiling_key_variants)
{
    auto result6 = RunReverseV2Tiling({4, 32}, {1}, ge::DT_INT32, false, MakeLegacyCompileInfo(48, 2048, 16, 1));
    ASSERT_EQ(result6.status, ge::GRAPH_SUCCESS);

    auto result5 = RunReverseV2Tiling({4, 256}, {1}, ge::DT_INT32, false, MakeLegacyCompileInfo());
    ASSERT_EQ(result5.status, ge::GRAPH_SUCCESS);

    auto result4 = RunReverseV2Tiling({4, 2, 32}, {2}, ge::DT_INT32, false, MakeLegacyCompileInfo());
    ASSERT_EQ(result4.status, ge::GRAPH_SUCCESS);

    auto result3 = RunReverseV2Tiling({4, 32}, {0}, ge::DT_INT32, false, MakeLegacyCompileInfo(48, 2048, 16, 1));
    ASSERT_EQ(result3.status, ge::GRAPH_SUCCESS);

    auto result2 = RunReverseV2Tiling({4, 24}, {0}, ge::DT_INT32, false, MakeLegacyCompileInfo());
    ASSERT_EQ(result2.status, ge::GRAPH_SUCCESS);

    auto result1 = RunReverseV2Tiling({4, 32}, {0}, ge::DT_INT32, false, MakeLegacyCompileInfo());
    ASSERT_EQ(result1.status, ge::GRAPH_SUCCESS);

    auto result0 = RunReverseV2Tiling({4, 8}, {0}, ge::DT_INT32, false, MakeLegacyCompileInfo());
    ASSERT_EQ(result0.status, ge::GRAPH_SUCCESS);

    auto result11 = RunReverseV2Tiling({2, 2049}, {0}, ge::DT_INT32, false,
                                       MakeLegacyCompileInfo(48, 2048, 1024, 1, 4096, 1));
    ASSERT_EQ(result11.status, ge::GRAPH_SUCCESS);
}

TEST_F(ReverseV2ExtraTiling, legacy_split_axes_insert_and_special_inner_shape)
{
    auto info = MakeLegacyCompileInfo(48, 8192, 1024, 1);
    auto result = RunReverseV2Tiling({4, 32}, {0, 1}, ge::DT_INT32, false, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, legacy_split_axes_second_insert)
{
    auto info = MakeLegacyCompileInfo(48, 2048, 1024, 2);
    auto result = RunReverseV2Tiling({49, 2, 4}, {2}, ge::DT_INT32, false, info, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, legacy_resets_tiling_key_when_last_inner_is_one)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({1}, {0}, ge::DT_INT32, false, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, legacy_merges_inner_dim_one)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({2, 1, 4}, {0}, ge::DT_INT32, false, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, legacy_merges_same_status_dims)
{
    auto info = MakeLegacyCompileInfo();
    auto result = RunReverseV2Tiling({2, 4, 8}, {0}, ge::DT_INT32, false, info);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(ReverseV2ExtraTiling, direct_tiling_data_and_run_info_strings)
{
    ResizeV2TilingData data;
    data.Init();
    data.tiling_key = 4;
    data.is_split_axis_reverse = 1;
    data.split_part_num = 2;
    data.split_dim = 8;
    data.inner_real_dims = 2;
    data.outer_real_dims = 1;
    data.core_num = CORE_NUM_ARCH35;
    EXPECT_FALSE(data.ToString().empty());

    ReverseRunInfo run;
    run.Init();
    run.real_shape_size = 2;
    run.reverse_shape[0] = 4;
    run.reverse_shape[1] = 8;
    run.reverse_status[0] = true;
    run.shape_size = 32;
    run.first_dim_num = 4;
    EXPECT_FALSE(run.OriginInfoToString().empty());
    EXPECT_FALSE(run.MergeInfoToString().empty());
}

TEST_F(ReverseV2ExtraTiling, parse_success_all_vars)
{
    const std::string json =
        R"({"vars": {"core_num": 32, "max_elements": 2048, "max_elements_last_large_size": 1024, "dtype_rate": 1, "topk_threshold": 64, "is_vconcat": 0}})";
    EXPECT_EQ(RunTilingParse(json), ge::GRAPH_SUCCESS);
}

TEST_F(ReverseV2ExtraTiling, parse_missing_topk_threshold)
{
    const std::string json =
        R"({"vars": {"core_num": 32, "max_elements": 2048, "max_elements_last_large_size": 1024, "dtype_rate": 1, "is_vconcat": 0}})";
    EXPECT_EQ(RunTilingParse(json), ge::GRAPH_FAILED);
}

TEST_F(ReverseV2ExtraTiling, parse_missing_is_vconcat)
{
    const std::string json =
        R"({"vars": {"core_num": 32, "max_elements": 2048, "max_elements_last_large_size": 1024, "dtype_rate": 1, "topk_threshold": 64}})";
    EXPECT_EQ(RunTilingParse(json), ge::GRAPH_FAILED);
}

} // namespace
