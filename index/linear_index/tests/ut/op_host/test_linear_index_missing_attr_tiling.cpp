/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * axis(-1)/combine(false) 均为 OPTIONAL 属性（linear_index_def.cpp 中声明默认值），GE 图模式下可能未下发。
 * 未兜底时 tiling 对 GetAttrPointer 返回的空指针直接解引用导致段错误；兜底后缺省按默认值继续 tiling。
 * 用例覆盖：
 *   - 缺省 axis+combine：tiling 成功，tilingKey 与显式下发 axis=-1/combine=false 一致（二维场景），
 *     且从 tiling 数据读回 target 断言——验证缺省 axis 兜底为 -1（dim=-1+varShapeSize=1，target=shape_data[1]）
 *   - 显式下发 axis=-1/combine=false：对照，tilingKey/target/selfStride 与缺省用例逐一一致（二维场景）
 *   - 缺省 combine（axis 显式 0）：三维场景下沉的数据依赖断言场景，tilingKey 不含合轴分量
 *   - 显式下发 axis=0/combine=true：对照（三维合轴场景，tilingKey 含 COMBINE_DIM0 分量，selfStride=shape_data[1]）
 *   - 显式下发 axis=1/combine=true（三维非合轴维度）：selfStride=shape_data[1]，target=shape_data[1]
 */
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

// UT fixture（宿主类，独立命名避免与同目录其他测试冲突）
class LinearIndexMissingAttrTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LinearIndexMissingAttrTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LinearIndexMissingAttrTiling TearDown" << std::endl; }
};

namespace {
struct LinearIndexMissingAttrCompileInfo {
    int32_t totalCoreNum = 30;
    uint64_t ubSizePlatForm = 0;
    uint64_t workspaceSize = 0;
};

struct LinearIndexMissingAttrCase {
    bool withAxis; // false: NodeAttrs 不下发 axis，模拟 GE 图模式缺省；true: 显式下发
    int64_t axis;
    bool withCombine; // false: 不下发 combine；true: 显式下发
    bool combine;
    bool isThreeDim; // false: 二维场景（indices {63806}，shape {2}）；true: 三维场景（indices {638,13}，shape {3}）
};

// 通用构建：按用例决定是否下发 axis/combine，喂 shape 常量张量数据；
// 返回 tiling 结果，tiling 成功时经出参回填 tilingKey/target/selfStride 供断言
static ge::graphStatus RunLinearIndexMissingAttrCase(const LinearIndexMissingAttrCase& c, uint64_t& outKey,
                                                     uint64_t& outTarget, uint64_t& outSelfStride)
{
    std::string op_type("LinearIndex");
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    LinearIndexMissingAttrCompileInfo compile_info;
    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    if (!kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init()) {
        return ge::GRAPH_FAILED;
    }
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    if (tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    // 二维场景，indices 会被 slice 成一维；三维场景，indices 被 slice 成二维
    gert::StorageShape indic_shape = c.isThreeDim ? gert::StorageShape{{638, 13}, {638, 13}} :
                                                    gert::StorageShape{{63806}, {63806}};
    gert::StorageShape input_shape = c.isThreeDim ? gert::StorageShape{{3}, {3}} : gert::StorageShape{{2}, {2}};
    gert::StorageShape output_shape = c.isThreeDim ? gert::StorageShape{{8294}, {8294}} :
                                                     gert::StorageShape{{63806}, {63806}};

    // shape 常量张量数据：二维喂 {3, 379}，三维喂 {345, 379, 2}（值仅用于校验 target/selfStride 兜底语义）
    std::vector<int32_t> shapeData = c.isThreeDim ? std::vector<int32_t>{345, 379, 2} : std::vector<int32_t>{3, 379};
    // 参照 gather_v2 arch35 UT 的 SetConstInput：Tensor 对象与数据连续存放，ConstInput 按索引挂载
    std::unique_ptr<uint8_t[]> shapeTensorHolder(
        new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * shapeData.size()]);
    auto shapeTensor = reinterpret_cast<gert::Tensor*>(shapeTensorHolder.get());
    gert::Tensor tensor({{static_cast<int64_t>(shapeData.size())}, {static_cast<int64_t>(shapeData.size())}},
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
    std::memcpy(shapeTensor, &tensor, sizeof(gert::Tensor));
    auto tensorData = reinterpret_cast<int32_t*>(shapeTensor + 1);
    for (size_t i = 0; i < shapeData.size(); ++i) {
        tensorData[i] = shapeData[i];
    }
    shapeTensor->SetData(gert::TensorData{tensorData});
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    constTensors.push_back(std::make_pair(1U, std::move(shapeTensorHolder)));

    // 按需拼属性：缺省的属性不进 NodeAttrs，模拟 GE 图模式未下发
    vector<pair<string, Ops::NN::AnyValue>> attrs;
    if (c.withAxis) {
        attrs.push_back({"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(c.axis)});
    }
    if (c.withCombine) {
        attrs.push_back({"combine", Ops::NN::AnyValue::CreateFrom<bool>(c.combine)});
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType("LinearIndex")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&indic_shape, &input_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(constTensors)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus status = tiling_func(tiling_context);
    if (status == ge::GRAPH_SUCCESS && tiling_context->GetRawTilingData() != nullptr) {
        outKey = tiling_context->GetTilingKey();
        // tiling 数据布局与 LinearIndexTilingData 字段序一致（tiling.h），
        // target 是第 13 个 uint64 字段、selfStride 是第 14 个
        const uint64_t* fields = reinterpret_cast<const uint64_t*>(tiling_context->GetRawTilingData()->GetData());
        outTarget = fields[12];
        outSelfStride = fields[13];
    }
    return status;
}

// 便捷封装：断言 tiling 成功且 tilingKey/target/selfStride 等于期望值
static void RunAndCheck(const LinearIndexMissingAttrCase& c, uint64_t expectedKey, uint64_t expectedTarget,
                        uint64_t expectedSelfStride)
{
    uint64_t key = 0;
    uint64_t target = 0;
    uint64_t selfStride = 0;
    EXPECT_EQ(RunLinearIndexMissingAttrCase(c, key, target, selfStride), ge::GRAPH_SUCCESS) << "tiling should succeed";
    EXPECT_EQ(key, expectedKey) << "tilingKey mismatch";
    EXPECT_EQ(target, expectedTarget) << "target mismatch";
    EXPECT_EQ(selfStride, expectedSelfStride) << "selfStride mismatch";
}

} // namespace

// 缺省 axis+combine（均不下发）：二维场景，按默认 axis=-1/combine=false 兜底。
// dim=-1+varShapeSize(2)=1 → target=shape_data[1]=379，与显式对照一致——若兜底值误写为 0/1，
// dim 变化会令 target 落向 shape_data[0]/shape_data[2]（越界跳过后 target=0），用例必然失配
TEST_F(LinearIndexMissingAttrTiling, default_semantics_missing_both_attrs_2dim)
{
    LinearIndexMissingAttrCase c{false, -1, false, false, false};
    RunAndCheck(c, 1, 379, 0);
}

// 对照：显式下发 axis=-1/combine=false（二维场景），target/selfStride 与缺省用例逐一一致
TEST_F(LinearIndexMissingAttrTiling, explicit_axis_and_combine_2dim)
{
    LinearIndexMissingAttrCase c{true, -1, true, false, false};
    RunAndCheck(c, 1, 379, 0);
}

// 缺省 combine（axis 显式 0）：三维场景，combine 兜底 false 则 tilingKey 不含合轴分量（= 1），
// target=shape_data[0]=345、selfStride 保持 0（不合轴）
TEST_F(LinearIndexMissingAttrTiling, default_semantics_missing_combine_3dim)
{
    LinearIndexMissingAttrCase c{true, 0, false, true, true};
    RunAndCheck(c, 1, 345, 0);
}

// 对照：显式下发 axis=0/combine=true（三维合轴场景），tilingKey 含 COMBINE_DIM0 分量（= 11），
// selfStride=shape_data[1]=379、target=shape_data[0]=345
TEST_F(LinearIndexMissingAttrTiling, explicit_combine_3dim)
{
    LinearIndexMissingAttrCase c{true, 0, true, true, true};
    RunAndCheck(c, 11, 345, 379);
}

// 对照：显式下发 axis=1/combine=true（三维非合轴维度），selfStride=shape_data[1]=379、target=shape_data[1]=379
TEST_F(LinearIndexMissingAttrTiling, explicit_axis1_combine_3dim)
{
    LinearIndexMissingAttrCase c{true, 1, true, true, true};
    RunAndCheck(c, 21, 379, 379);
}
