/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"
#include "../../../op_host/rms_norm_grad_tiling.h"

using namespace ge;

namespace {
constexpr const char* OP_TYPE = "RmsNormGrad";

// Compile info type registered by RmsNormGrad; the registered tiling_parse leaves it untouched.
struct RmsNormCompileInfo {};

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// Hardware description of an Ascend950 target (64 cores) whose UB size is `ubSize` bytes.
std::string MakeCompileInfoString(const char* ubSize)
{
    return std::string(R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", )"
                       R"("Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, )"
                       R"("Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, )"
                       R"("UB_SIZE": )") +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, )"
           R"("CORE_NUM": 64, "socVersion": "Ascend950"}})";
}

// Parsed platform resources of one Ascend950 (regbase) target; `platform` backs the parse and the tiling context.
struct PlatformFixture {
    explicit PlatformFixture(const char* ubSize) : compileInfoString(MakeCompileInfoString(ubSize))
    {
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
        (void)platform.Init();
    }

    // Copies the parsed resources into the `fe::PlatFormInfos` instance referenced by a context.
    void Attach(fe::PlatFormInfos& info)
    {
        info.SetPlatformRes("version", socVersion);
        info.SetPlatformRes("SoCInfo", socInfos);
        info.SetPlatformRes("AICoreSpec", aicoreSpec);
        info.SetCoreNumByCoreType("AICore");
        info.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }

    std::string compileInfoString;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion;
    fe::PlatFormInfos platform;
};

// Runs the registered tiling_parse of RmsNormGrad; it only has to succeed for the fixture to be usable.
ge::graphStatus RunTilingParse(PlatformFixture& fixture, RmsNormCompileInfo& compileInfo)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto holder = gert::KernelRunContextFaker()
                      .SetOpType(OP_TYPE)
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(fixture.compileInfoString.c_str()),
                               reinterpret_cast<void*>(&fixture.platform)})
                      .Outputs({static_cast<void*>(&compileInfo)})
                      .Build();
    auto* context = holder.GetContext<gert::TilingParseContext>();
    (void)context->GetPlatformInfo()->Init();
    fixture.Attach(*context->GetPlatformInfo());
    return impl->tiling_parse(holder.GetContext<gert::KernelContext>());
}

// Shapes of one RmsNormGrad node: dy/x/rstd/gamma and dx/dgamma, where dx has the shape of dy and dgamma the one
// of gamma.
struct RmsNormGradShapes {
    gert::StorageShape dy;
    gert::StorageShape x;
    gert::StorageShape rstd;
    gert::StorageShape gamma;
    gert::StorageShape dx;
    gert::StorageShape dgamma;
};

RmsNormGradShapes MakeShapes(std::initializer_list<int64_t> dy, std::initializer_list<int64_t> x,
                             std::initializer_list<int64_t> rstd, std::initializer_list<int64_t> gamma)
{
    RmsNormGradShapes shapes;
    shapes.dy = MakeShape(dy);
    shapes.x = MakeShape(x);
    shapes.rstd = MakeShape(rstd);
    shapes.gamma = MakeShape(gamma);
    shapes.dx = shapes.dy;
    shapes.dgamma = shapes.gamma;
    return shapes;
}

// Builds a tiling context of a 4-input/2-output RmsNormGrad node (dy/x/gamma/dx in fp16, rstd/dgamma in fp32).
// `tilingData` is the buffer returned by gert::TilingData::CreateCap.
gert::KernelRunContextHolder MakeTilingContext(PlatformFixture& fixture, RmsNormCompileInfo* compileInfo,
                                               RmsNormGradShapes& shapes, void* tilingData)
{
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&shapes.dy, &shapes.x, &shapes.rstd, &shapes.gamma})
                      .OutputShapes({&shapes.dx, &shapes.dgamma})
                      .CompileInfo(compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&fixture.platform))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData)
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    fixture.Attach(*holder.GetContext<gert::TilingContext>()->GetPlatformInfo());
    return holder;
}

// Exposes the shape comparison that holds the log statement under test.
struct RmsNormGradRegbaseProbe : optiling::RmsNormGradRegbaseTiling {
    using RmsNormGradRegbaseTiling::RmsNormGradRegbaseTiling;
    ge::graphStatus CheckShapesEqualForTest(gert::Shape& lhsShape, gert::Shape& rhsShape)
    {
        return CheckShapesEqual(lhsShape, rhsShape);
    }
};

// Exposes IsCapable(), which DoTiling evaluates before DoOpTiling.
struct RmsNormGradBigMProbe : optiling::RmsNormGradBigMTiling {
    using RmsNormGradBigMTiling::RmsNormGradBigMTiling;
    bool IsCapableForTest() { return IsCapable(); }
};
} // namespace

// covers rms_norm_grad_regbase_tiling.cpp:86
// dy 为 3 维、x 为 2 维时，Regbase 模板的 CheckShapesEqual 记录两者的维度数并返回 GRAPH_FAILED。
// 注册入口 Tiling4RmsNormGrad 的 CheckInputDim 会先一步拒绝该输入，
// 因此这里直接驱动模板的 DoTiling。
TEST(RmsNormGradLogTextTiling, regbase_check_shapes_equal_rejects_different_dim_nums)
{
    PlatformFixture fixture("245760");
    RmsNormCompileInfo compileInfo{};
    ASSERT_EQ(RunTilingParse(fixture, compileInfo), ge::GRAPH_SUCCESS);

    auto shapes = MakeShapes({2, 3, 4}, {6, 4}, {6}, {4});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(fixture, &compileInfo, shapes, tilingData.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    RmsNormGradRegbaseProbe tiling(context);

    auto dyShape = context->GetInputShape(0)->GetStorageShape();
    auto xShape = context->GetInputShape(1)->GetStorageShape();
    EXPECT_EQ(tiling.CheckShapesEqualForTest(dyShape, xShape), ge::GRAPH_FAILED);
    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_FAILED);
}

// covers rms_norm_grad_regbase_big_m_tiling.cpp:86
// Big M 模板：平台 UB 仅 512 字节时 dgamma 的 stage 1 可用空间 aInnerMax 为 0（小于 8），
// DgammaDoTiling 记录“stage 1 不适用”并返回 GRAPH_PARAM_INVALID
// 对照：同一输入在常规 UB（245760 字节）下由 Big M 模板 tiling 成功（tilingKey=9000）
TEST(RmsNormGradLogTextTiling, big_m_dgamma_stage1_is_not_capable_when_ub_is_too_small)
{
    auto shapes = MakeShapes({4096, 1024}, {4096, 1024}, {4096}, {1024});

    // 对照：常规 UB 下同一输入由 Big M 模板承接，说明下面的小 UB 用例确实进入了该模板
    PlatformFixture regularFixture("245760");
    RmsNormCompileInfo regularCompileInfo{};
    ASSERT_EQ(RunTilingParse(regularFixture, regularCompileInfo), ge::GRAPH_SUCCESS);
    auto regularTilingData = gert::TilingData::CreateCap(4096);
    auto regularHolder = MakeTilingContext(regularFixture, &regularCompileInfo, shapes, regularTilingData.get());
    auto* regularContext = regularHolder.GetContext<gert::TilingContext>();
    RmsNormGradBigMProbe regularTiling(regularContext);
    ASSERT_EQ(regularTiling.DoTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(regularContext->GetTilingKey(), 9000U);

    PlatformFixture smallUbFixture("512");
    RmsNormCompileInfo smallUbCompileInfo{};
    ASSERT_EQ(RunTilingParse(smallUbFixture, smallUbCompileInfo), ge::GRAPH_SUCCESS);
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(smallUbFixture, &smallUbCompileInfo, shapes, tilingData.get());
    RmsNormGradBigMProbe tiling(holder.GetContext<gert::TilingContext>());

    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_PARAM_INVALID);
    // IsCapable 与 UB 无关，这里排除“模板不适用”这一返回来源
    EXPECT_TRUE(tiling.IsCapableForTest());
}
