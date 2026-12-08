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
 * epsilon 为 OPTIONAL 属性（layer_norm_quant_def.cpp 中声明默认值 1e-5），GE 图模式下可能未下发。
 * 未兜底时 tiling 对 GetAttrPointer 返回的空指针直接解引用导致段错误；兜底后缺省按默认值 1e-5 继续 tiling。
 * 用例覆盖：
 *   - 缺省 epsilon：tiling 成功且 tilingData.epsStr == 1e-5（arch22/arch35 两腿）
 *   - 显式下发 epsilon：tilingData.epsStr == 下发值（对照，证明缺省兜底与显式链路一致）
 */
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../op_host/layer_norm_quant_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;

// UT fixture（宿主类）
class LayerNormQuantMissingAttrTiling : public testing::Test {};

namespace {
struct LayerNormQuantCompileInfo {
    uint32_t coreNum = 0;
    uint32_t sysWorkspaceSize = 0;
    uint64_t ubSize = 0;
    bool isRegbase = false;
};

struct LayerNormQuantEpsCase {
    bool withEps; // false: NodeAttrs 不下发 epsilon，模拟 GE 图模式缺省；true: 显式下发
    float eps;
    bool isRegbase; // true: arch35(regbase) 腿，tiling 写入 LayerNormQuantRegTilingData；
                    // false: arch22 腿，tiling 写入 LayerNormQuantTilingData
};

// 探测某 TilingData 类中 epsStr 相对 SaveToBuffer 起始的实际偏移：
// 宏类不能在 raw buffer 上用 getter 读（成员缓存未构造），这里把哨兵值经 SaveToBuffer
// 落到清零后的局部缓冲，再反扫定位，偏移与断言读取所用的码流同源。
// 哨兵取正常 tiling 计数不可能出现的位组合，避免误匹配前置计数字段。
template <typename T>
static size_t ProbeEpsStrOffset()
{
    T tilingData;
    const float sentinel = 1.2345e28f; // 位模式 0x667FF7C6
    tilingData.set_epsStr(sentinel);
    std::vector<uint8_t> buf(tilingData.GetDataSize(), 0);
    tilingData.SaveToBuffer(buf.data(), buf.size());
    for (size_t i = 0; i + sizeof(float) <= buf.size(); i++) {
        if (std::memcmp(buf.data() + i, &sentinel, sizeof(float)) == 0) {
            return i;
        }
    }
    return static_cast<size_t>(-1);
}

// 通用构建：按用例决定是否下发 epsilon，断言 tiling 成功且 epsStr 等于期望值
static void RunLayerNormQuantEpsCase(const LayerNormQuantEpsCase& c, const char* tag, map<string, string> npuArchs)
{
    gert::StorageShape inputShape = {{24, 1, 11264}, {24, 1, 11264}};
    gert::StorageShape gammaShape = {{1, 11264}, {1, 11264}};
    gert::StorageShape scaleShape = {{1, 1}, {1, 1}};
    gert::StorageShape outShape = {{24, 1, 11264}, {24, 1, 11264}};
    gert::StorageShape reduceShape = {{24, 1}, {24, 1}};

    map<string, string> socInfos, aicoreSpec, intrinsics;
    const std::string compileInfoStr = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";

    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    LayerNormQuantCompileInfo compileInfo;

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LayerNormQuant")->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LayerNormQuant")->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(5, 2)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuArchs);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    // TilingContextFaker 不可拷贝，属性列表先拼好再一次性链式构造
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    if (c.withEps) {
        attrs = {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(c.eps)}};
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType("LayerNormQuant")
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&inputShape, &gammaShape, &gammaShape, &scaleShape, &scaleShape})
                      .OutputShapes({&outShape, &reduceShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx->GetPlatformInfo(), nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", npuArchs);

    EXPECT_EQ(tilingFunc(ctx), ge::GRAPH_SUCCESS) << "[" << tag << "] tiling should succeed";
    // 宏定义的 TilingData 类（TILING_DATA_FIELD_DEF）的 getter 读的是构造期成员缓存，
    // TilingContext 的 raw tiling buffer 上 reinterpret 出来的对象没有该缓存，不能直接 GetTilingData<T>()->get_xxx()。
    // 这里按 raw 码流 + 字段偏移读 epsStr。两条腿写入的 tiling 类型不同（布局字段序也不同），
    // 偏移用 ProbeEpsStrOffset 按本次用例对应 arch 的 TilingData 类型实测得出，不与另一条腿的布局耦合：
    //   - arch22 腿：LayerNormQuantTilingData
    //   - arch35(regbase) 腿：LayerNormQuantRegTilingData
    size_t epsOffset = c.isRegbase ? ProbeEpsStrOffset<optiling::LayerNormQuantRegTilingData>() :
                                     ProbeEpsStrOffset<optiling::LayerNormQuantTilingData>();
    ASSERT_NE(epsOffset, static_cast<size_t>(-1)) << "[" << tag << "] epsStr offset probe failed";
    const auto* raw = ctx->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_GE(raw->GetDataSize(), epsOffset + sizeof(float));
    float epsRead = 0.0f;
    std::memcpy(&epsRead, static_cast<const uint8_t*>(raw->GetData()) + epsOffset, sizeof(float));
    EXPECT_FLOAT_EQ(epsRead, c.eps) << "[" << tag << "] epsStr should be " << c.eps;
}

} // namespace

// 缺省 epsilon：arch22 腿（NpuArch 2201 -> 非 regbase），tiling 成功且按 def 默认值 1e-5 兜底
TEST_F(LayerNormQuantMissingAttrTiling, default_semantics_arch22_missing_epsilon)
{
    LayerNormQuantEpsCase c{false, 1e-5f, false};
    RunLayerNormQuantEpsCase(c, "arch22-missing", {{"NpuArch", "2201"}});
}

// 缺省 epsilon：arch35/regbase 腿（NpuArch 3510），tiling 成功且按 def 默认值 1e-5 兜底
TEST_F(LayerNormQuantMissingAttrTiling, default_semantics_arch35_missing_epsilon)
{
    LayerNormQuantEpsCase c{false, 1e-5f, true};
    RunLayerNormQuantEpsCase(c, "arch35-missing", {{"NpuArch", "3510"}});
}

// 对照：显式下发 epsilon=0.01，epsStr 应为下发值（arch22 腿）
TEST_F(LayerNormQuantMissingAttrTiling, explicit_epsilon_arch22)
{
    LayerNormQuantEpsCase c{true, 0.01f, false};
    RunLayerNormQuantEpsCase(c, "arch22-explicit", {{"NpuArch", "2201"}});
}

// 对照：显式下发 epsilon=0.01，epsStr 应为下发值（arch35 腿）
TEST_F(LayerNormQuantMissingAttrTiling, explicit_epsilon_arch35)
{
    LayerNormQuantEpsCase c{true, 0.01f, true};
    RunLayerNormQuantEpsCase(c, "arch35-explicit", {{"NpuArch", "3510"}});
}
