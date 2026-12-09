/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// quant_batch_matmul_v4_pergroup_arch35_tiling.cpp 的 UT。
// 说明：被测类头文件的依赖链在 UT 编译目标中无法完整解析，因此本用例不直接 include 被测头文件，而是：
//   1) 通过 TilingRegistry 以 pergroup_arch35 优先级直接调度被测 tiling 模板（类的定义与实现均在 tiling obj 中）；
//   2) platform 侧经 version/NpuArch 伪造 3510/9201/9202，覆盖 IsCapable 的平台分支与 aivM 按 arch 取除数逻辑；
//   3) 辅以一条走算子注册入口（opImpl->tiling）的集成用例，覆盖 npuArch=DAV_9201 且 A4W4 到 pergroup_arch35 的路由。
// 断言语义：RunArch35Tiling 返回 SUCCESS 即 pergroup_arch35 tiling 成功；分析失败与 IsCapable 拒绝均表现为
// GRAPH_FAILED。

#include <gtest/gtest.h>
#include "op_common/op_host/util/op_const_def.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_string_utils.h"

#include "op_host/tiling_templates_registry.h"
#include "../../../op_host/op_tiling/quant_batch_matmul_v4_compile_info.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v4_tiling_key.h"
#include "../../../../quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_kernel_tiling_data.h"
#include "common/inc/op_host/op_const_def_nn.h"

using namespace ut_str;

namespace {
// 与 op_tiling/quant_batch_matmul_v4_tiling_registry.cpp 中的 PERGROUP_ARCH35_PRIORITY 保持一致
constexpr int32_t QBMMV4_PERGROUP_ARCH35_PRIORITY = 6;

// A4W4(int4 K-G 量化) pergroup_arch35 用例配置：默认值为 9201 上合法场景 m=256, k=1024, n=256, groupSizeK=256
struct Arch35UtCfg {
    int64_t m = 256;
    int64_t k = 1024;
    int64_t n = 256;
    int64_t groupSize = 256;
    bool transA = false;
    bool transB = true;

    ge::DataType x1Dtype = ge::DT_INT4;
    ge::DataType x2Dtype = ge::DT_INT4;
    ge::DataType cDtype = ge::DT_BF16;
    ge::DataType x1ScaleDtype = ge::DT_FLOAT;
    ge::DataType x2ScaleDtype = ge::DT_FLOAT;
    ge::DataType x2OffsetDtype = ge::DT_FLOAT16;

    bool hasX1Scale = true;
    bool hasX2Scale = true;
    bool hasX2Offset = true;

    std::vector<int64_t> x1Dims;       // 为空时取 {m, k}
    std::vector<int64_t> x2Dims;       // 为空时按 transB=true 取 {n, k}（ND 布局）
    std::vector<int64_t> x1ScaleDims;  // 为空时取 {m, 1}
    std::vector<int64_t> x2ScaleDims;  // 为空时取 {k / groupSize, n}
    std::vector<int64_t> x2OffsetDims; // 为空时取 {k / groupSize, n}

    ge::Format x1Format = ge::FORMAT_ND;
    ge::Format x2Format = ge::FORMAT_ND;

    bool withGroupSizeAttr = true;

    // IsCapable 读取 platform 的 NpuArch；TilingFunc 读取 compileInfo 的 npuArch，二者需同步伪造
    std::string socVersion = "Ascend960DT"; // NpuArch: 9201
    NpuArch npuArch = NpuArch::DAV_9201;

    uint32_t aicNum = 32;
    uint64_t ubSize = 253952;
    uint64_t l1Size = 1048576;
    uint64_t l0aSize = 65536;
    uint64_t l0bSize = 65536;
    uint64_t l0cSize = 262144;

    bool withWorkspace = true;
    uint64_t tilingDataCap = 4096;
};

// 持有 faker 上下文，保证用例生命周期内指针有效
class Arch35UtEnv {
public:
    explicit Arch35UtEnv(Arch35UtCfg cfg) : cfg_(std::move(cfg)) { SetUp(); }

    // 只调度 pergroup_arch35 模板：结果无歧义
    ge::graphStatus RunArch35Tiling()
    {
        return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(
            Ctx(), std::vector<int32_t>{QBMMV4_PERGROUP_ARCH35_PRIORITY});
    }

    // 走算子注册入口：TilingFunc 依 compileInfo.npuArch=DAV_9201 且 A4W4 路由到 pergroup_arch35
    ge::graphStatus RunOpEntryTiling()
    {
        auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantBatchMatmulV4");
        if (opImpl == nullptr || opImpl->tiling == nullptr) {
            return ge::GRAPH_FAILED;
        }
        return opImpl->tiling(Ctx());
    }

    gert::TilingContext* Ctx() { return holder_.GetContext<gert::TilingContext>(); }

    // tiling 成功后，从 raw tiling data 解出的落盘结果（QuantBatchMatmulV3TilingData 布局）
    const QuantBatchMatmulV3TilingData* Td()
    {
        return reinterpret_cast<const QuantBatchMatmulV3TilingData*>(Ctx()->GetRawTilingData()->GetData());
    }

private:
    void SetUp()
    {
        const auto& cfg = cfg_;
        gert::StorageShape x1Shape = MakeStorageShape(cfg.x1Dims.empty() ? std::vector<int64_t>{cfg.m, cfg.k} :
                                                                           cfg.x1Dims);
        gert::StorageShape x2Shape = MakeStorageShape(cfg.x2Dims.empty() ? std::vector<int64_t>{cfg.n, cfg.k} :
                                                                           cfg.x2Dims);
        gert::StorageShape x1ScaleShape = MakeStorageShape(cfg.x1ScaleDims.empty() ? std::vector<int64_t>{cfg.m, 1} :
                                                                                     cfg.x1ScaleDims);
        gert::StorageShape x2ScaleShape = MakeStorageShape(
            cfg.x2ScaleDims.empty() ? std::vector<int64_t>{cfg.k / cfg.groupSize, cfg.n} : cfg.x2ScaleDims);
        gert::StorageShape x2OffsetShape = MakeStorageShape(
            cfg.x2OffsetDims.empty() ? std::vector<int64_t>{cfg.k / cfg.groupSize, cfg.n} : cfg.x2OffsetDims);
        gert::StorageShape outputShape = MakeStorageShape({cfg.m, cfg.n});

        InitPlatform();

        compileInfo_ = {};
        compileInfo_.aicNum = cfg.aicNum;
        compileInfo_.ubSize = cfg.ubSize;
        compileInfo_.l1Size = cfg.l1Size;
        compileInfo_.l0aSize = cfg.l0aSize;
        compileInfo_.l0bSize = cfg.l0bSize;
        compileInfo_.l0cSize = cfg.l0cSize;
        // TilingFunc 按 npuArch 路由：DAV_9201 + A4W4 -> {pergroup_arch35}
        compileInfo_.socVersion = platform_ascendc::SocVersion::ASCEND950;
        compileInfo_.npuArch = cfg.npuArch;
        compileInfo_.supportMmadS8S4 = false;

        rawTilingData_ = gert::TilingData::CreateCap(cfg.tilingDataCap);
        if (cfg.withWorkspace) {
            workspaceBuf_ = gert::ContinuousVector::Create<size_t>(64);
        }

        gert::TilingContextFaker faker;
        faker.SetOpType("QuantBatchMatmulV4");
        faker.NodeIoNum(10, 1);
        faker.IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
        std::vector<void*> inputShapes(10, nullptr);
        inputShapes[0] = &x1Shape;
        inputShapes[1] = &x2Shape;
        inputShapes[3] = cfg.hasX1Scale ? &x1ScaleShape : nullptr;
        inputShapes[4] = cfg.hasX2Scale ? &x2ScaleShape : nullptr;
        inputShapes[7] = cfg.hasX2Offset ? &x2OffsetShape : nullptr;
        faker.InputShapes(inputShapes);
        faker.NodeInputTd(0, cfg.x1Dtype, cfg.x1Format, cfg.x1Format);
        faker.NodeInputTd(1, cfg.x2Dtype, cfg.x2Format, cfg.x2Format);
        faker.NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND); // bias: A4W4 场景必须为空
        faker.NodeInputTd(3, cfg.x1ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        faker.NodeInputTd(4, cfg.x2ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        faker.NodeInputTd(5, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND); // y_scale: 为空
        faker.NodeInputTd(6, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND);   // x1_offset: 为空
        faker.NodeInputTd(7, cfg.x2OffsetDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        faker.NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND); // y_offset: 为空
        faker.NodeInputTd(9, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND);  // x2_table: 为空
        faker.NodeOutputTd(0, cfg.cDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        faker.OutputShapes({&outputShape});
        std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
            {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
            {"compute_type", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
            {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(cfg.transA)},
            {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(cfg.transB)}};
        if (cfg.withGroupSizeAttr) {
            attrs.push_back({"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(cfg.groupSize)});
        }
        faker.NodeAttrs(attrs);
        faker.CompileInfo(&compileInfo_);
        faker.PlatformInfo(reinterpret_cast<char*>(&platformInfo_));
        faker.TilingData(rawTilingData_.get());
        if (cfg.withWorkspace) {
            faker.Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceBuf_.get()));
        }
        holder_ = faker.Build();
    }

    // hardware_info.socVersion 经 g_socToNpuArchMap 映射为 version/NpuArch：
    // Ascend960DT->9201, Ascend960PR->9202, Ascend950->3510
    // 注意：不得开启 Intrinsic_mmad——InitCompileInfo（quant_batch_matmul_v3_tiling_base.cpp）会在
    // supportMmadS8S4 时把 compileInfo_.npuArch 覆盖为 DAV_RESV，导致 DAV_9201 分支（usedCoreNum 强制、
    // aivM 除数）不再生效；本用例的 compileInfo_ 取自伪造 platform 而非 faker 的 CompileInfo 结构体。
    void InitPlatform()
    {
        const std::string hardware = std::string(R"({"hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0", )") +
                                     std::string(
                                         R"("Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true, )") +
                                     std::string(R"("Intrinsic_data_move_l12bt": true, )") +
                                     std::string(R"("UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576, )") +
                                     std::string(R"("L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, )") +
                                     std::string(R"("CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 32, )") +
                                     std::string(R"("core_type_list": "CubeCore,VectorCore", "socVersion": ")") +
                                     cfg_.socVersion + R"("}})";
        platformInfo_.Init();
        std::map<std::string, std::string> soc;
        std::map<std::string, std::string> spec;
        std::map<std::string, std::string> intrinsics;
        std::map<std::string, std::string> version;
        GetPlatFormInfos(hardware.c_str(), soc, spec, intrinsics, version);
        spec["cube_freq"] = "1800";
        platformInfo_.SetPlatformRes("SoCInfo", soc);
        platformInfo_.SetPlatformRes("AICoreSpec", spec);
        platformInfo_.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        platformInfo_.SetPlatformRes("version", version);
        platformInfo_.SetCoreNumByCoreType("AICore");
    }

    Arch35UtCfg cfg_;
    fe::PlatFormInfos platformInfo_;
    optiling::QuantBatchMatmulV4CompileInfo compileInfo_ = {};
    std::unique_ptr<uint8_t[]> rawTilingData_;
    std::unique_ptr<uint8_t[]> workspaceBuf_;
    gert::KernelRunContextHolder holder_;
};
} // namespace

// ---------------- A4W4 全流程：9201 成功路径 ----------------

TEST(QuantBatchMatmulV4Arch35FlowTest, A4W4BasicSuccess9201)
{
    Arch35UtEnv env(Arch35UtCfg{});
    ASSERT_EQ(env.RunArch35Tiling(), ge::GRAPH_SUCCESS);
    auto* ctx = env.Ctx();
    EXPECT_EQ(ctx->GetTilingKey(), GET_TPL_TILING_KEY(QBMMV4_B_TRANS, QBMMV4_INT4_ASYMMETRICAL, QBMMV4_OPTION_ATTR_NONE,
                                                      QBMMV4_NOT_WEIGHT_NZ, QBMMV4_SCALE_ND, QBMMV4_LUT_ASW));
    EXPECT_GT(ctx->GetBlockDim(), 0U);
    EXPECT_GT(ctx->GetWorkspaceSizes(1)[0], 0U);
    const auto* td = env.Td();
    EXPECT_EQ(td->matmulTiling.M, 256);
    EXPECT_EQ(td->matmulTiling.N, 256);
    EXPECT_EQ(td->matmulTiling.Ka, 1024);
    EXPECT_EQ(td->matmulTiling.baseM, 128);
    EXPECT_EQ(td->matmulTiling.baseN, 256);
    EXPECT_EQ(td->matmulTiling.baseK, 256); // baseK = groupSizeK
    EXPECT_EQ(td->params.groupSizeK, 256U);
    EXPECT_EQ(td->params.ubCalcN, 256U); // ubCalcN = baseN
    EXPECT_GT(td->params.ubCalcM, 0U);
}

TEST(QuantBatchMatmulV4Arch35FlowTest, A4W4Fp16OutSuccess)
{
    Arch35UtCfg cfg;
    cfg.cDtype = ge::DT_FLOAT16;
    Arch35UtEnv env(cfg);
    ASSERT_EQ(env.RunArch35Tiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.Ctx()->GetTilingKey(),
              GET_TPL_TILING_KEY(QBMMV4_B_TRANS, QBMMV4_INT4_ASYMMETRICAL, QBMMV4_OPTION_ATTR_NONE,
                                 QBMMV4_NOT_WEIGHT_NZ, QBMMV4_SCALE_ND, QBMMV4_LUT_ASW));
}

// 9201 上单块场景 usedCoreNum 由 1 强制为 2（int4->int8 预处理至少需要 2 核），blockDim 随之扩张
TEST(QuantBatchMatmulV4Arch35FlowTest, A4W4UsedCoreNumForcedToTwoOn9201)
{
    Arch35UtCfg cfg;
    cfg.m = 128; // 128/128 * 256/256 = 1 块
    cfg.n = 256;
    Arch35UtEnv env(cfg);
    ASSERT_EQ(env.RunArch35Tiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.Ctx()->GetBlockDim(), 2U);
}

// 3510 同配置回归：单块不强制扩核，同时验证 aivM 除数按 arch 区分（3510 取 2，扣减更大 -> ubCalcM 不小于 9201）
TEST(QuantBatchMatmulV4Arch35FlowTest, A4W4BasicSuccess3510AndAivMDivisorDiff)
{
    Arch35UtCfg cfg9201;
    Arch35UtEnv env9201(cfg9201);
    ASSERT_EQ(env9201.RunArch35Tiling(), ge::GRAPH_SUCCESS);
    const uint32_t ubCalcM9201 = env9201.Td()->params.ubCalcM;

    Arch35UtCfg cfg3510;
    cfg3510.socVersion = "Ascend950";
    cfg3510.npuArch = Ops::Base::DAV_3510;
    cfg3510.m = 128; // 单块：3510 无强制扩核
    cfg3510.n = 256;
    Arch35UtEnv env3510(cfg3510);
    ASSERT_EQ(env3510.RunArch35Tiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env3510.Ctx()->GetBlockDim(), 1U);
    EXPECT_GE(env3510.Td()->params.ubCalcM, ubCalcM9201); // 9201 除 1，3510 除 2
}

// ---------------- IsCapable 平台分支 ----------------

TEST(QuantBatchMatmulV4Arch35IsCapableTest, RejectArch9202)
{
    Arch35UtCfg cfg;
    cfg.socVersion = "Ascend960PR";
    cfg.npuArch = NpuArch::DAV_9202;
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED); // IsCapable 仅接受 DAV_3510/DAV_9201
}

TEST(QuantBatchMatmulV4Arch35IsCapableTest, RejectGroupSizeNotK256)
{
    Arch35UtCfg cfg;
    cfg.groupSize = 512; // groupSizeK = 512 & 0xFFFF != 256
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

// ---------------- 空 tensor / K==0 拦截（CheckPergroupBasicShapeConstraints） ----------------

TEST(QuantBatchMatmulV4Arch35ShapeGuardTest, FailWhenMZero)
{
    Arch35UtCfg cfg;
    cfg.m = 0;
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

TEST(QuantBatchMatmulV4Arch35ShapeGuardTest, FailWhenNZero)
{
    Arch35UtCfg cfg;
    cfg.n = 0;
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

TEST(QuantBatchMatmulV4Arch35ShapeGuardTest, FailWhenKZero)
{
    Arch35UtCfg cfg;
    cfg.k = 0; // 0 % 1024 == 0 会绕过对齐检查，须由非正拦截
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

// ---------------- CheckInputShapeRange（超 INT32_MAX 拒绝） ----------------

TEST(QuantBatchMatmulV4Arch35ShapeGuardTest, FailWhenX1DimOverInt32Range)
{
    Arch35UtCfg cfg;
    cfg.x1Dims = {2147483648LL, 1024}; // 2^31 > INT32_MAX
    cfg.x1ScaleDims = {2147483648LL, 1};
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

// ---------------- 其它分支 ----------------

TEST(QuantBatchMatmulV4Arch35InternalTest, DoOpTilingFailsWhenTilingDataCapacitySmall)
{
    Arch35UtCfg cfg;
    cfg.tilingDataCap = 16; // 小于 sizeof(QuantBatchMatmulV3TilingData)
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

TEST(QuantBatchMatmulV4Arch35InternalTest, GetWorkspaceSizeFailsWithoutWorkspace)
{
    Arch35UtCfg cfg;
    cfg.withWorkspace = false;
    Arch35UtEnv env(cfg);
    EXPECT_EQ(env.RunArch35Tiling(), ge::GRAPH_FAILED);
}

// 集成用例：走算子注册入口，验证 TilingFunc 依 compileInfo.npuArch=DAV_9201 + A4W4 路由到 pergroup_arch35
TEST(QuantBatchMatmulV4Arch35InternalTest, RouteToArch35ViaOpEntry)
{
    Arch35UtEnv env(Arch35UtCfg{});
    ASSERT_EQ(env.RunOpEntryTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.Ctx()->GetTilingKey(),
              GET_TPL_TILING_KEY(QBMMV4_B_TRANS, QBMMV4_INT4_ASYMMETRICAL, QBMMV4_OPTION_ATTR_NONE,
                                 QBMMV4_NOT_WEIGHT_NZ, QBMMV4_SCALE_ND, QBMMV4_LUT_ASW));
    EXPECT_EQ(env.Td()->matmulTiling.baseK, 256);
}
