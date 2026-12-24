/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "op_host/tiling_templates_registry.h"
#include "../../../op_host/op_tiling/fused_weight_quant_mat_mul_tiling_common.h"
#include "../../../op_host/op_tiling/arch35/fused_weight_quant_mat_mul_asw_tiling.h"
#include "../../../op_host/op_tiling/arch35/fused_weight_quant_mat_mul_asw_vc_tiling.h"
#include "../../../op_host/op_tiling/arch35/fused_weight_quant_mat_mul_iterbatch_tiling.h"
#include "../../../op_kernel/arch35/fused_weight_quant_mat_mul_tilingkey.h"
#include "test_cube_util.h"

using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;

namespace {
constexpr size_t kTilingDataSize = 8192;
constexpr size_t kWorkspaceSize = 4096;
constexpr uint64_t kFusedOpTypeShift = 36UL;
constexpr uint64_t kFusedOpTypeMask = 0x3UL;
constexpr uint64_t kIsBiasInt32Shift = 34UL;
constexpr uint64_t kIsBiasInt32Mask = 0x1UL;
constexpr uint64_t kIsWeightNzShift = 35UL;
constexpr uint64_t kIsWeightNzMask = 0x1UL;
constexpr uint64_t kSubAlgorithmShift = 12UL; // SOC(4)+SUB_SOC(2)+SCENARIO(2)+ALGORITHM(4)
constexpr uint64_t kSubAlgorithmMask = 0xFUL;
constexpr int64_t kUnsupportedGroupSize = 128;
constexpr int64_t kNzBlock = 16;

// 与底座 UT 相同的平台信息（Intrinsic_mmad 含 s8s4 → supportMmadS8S4 = true）
const std::string kS8S4CompileInfo = R"({
     "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0", "Intrinsic_fix_pipe_l0c2out": true,
                       "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l12bt": true,
                       "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                       "Intrinsic_fix_pipe_pre_conv_cast": true, "Intrinsic_mmad": true,
                       "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 16,
                       "cube_core_cnt": 16, "vector_core_cnt": 16, "core_type_list": "CubeCore,VectorCore",
                       "lut_type": "MTE2_QTABLE"}
                      })";
// 无 s8s4 特征的平台：TilingFunc 应直接报不支持
const std::string kNonS8S4CompileInfo = R"({
     "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0", "Intrinsic_fix_pipe_l0c2out": true,
                       "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l12bt": true,
                       "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                       "Intrinsic_fix_pipe_pre_conv_cast": true,
                       "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 16,
                       "cube_core_cnt": 16, "vector_core_cnt": 16, "core_type_list": "CubeCore,VectorCore"}
                      })";

struct FusedTilingParam {
    std::string caseName;
    int64_t m = 64;
    int64_t k = 64;
    int64_t n = 64;
    bool hasBias = false;
    ge::DataType biasDtype = ge::DT_FLOAT16;
    bool transA = false;
    bool transB = false;
    // 非法场景参数
    bool expectSuccess = true;
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType weightDtype = ge::DT_INT8;
    ge::DataType scaleDtype = ge::DT_UINT64;
    ge::DataType yDtype = ge::DT_FLOAT16;
    int64_t groupSize = 0;
    bool perChannelScale = true; // false → scale shape (1,) per-tensor
    vector<int64_t> scaleShape;
    bool hasAntiQuantOffset = false;
    bool hasQuantScale = false;
    std::string fusedOpType = "relu";
    std::string compileInfo = kS8S4CompileInfo;
    ge::Format xFormat = ge::FORMAT_ND;
    // A16W4（weight INT4 FRACTAL_NZ）专用：weight storage 4D [n1,k1,16,16]（transB 时 [k1,n1,16,16]），
    // origin 仍为 (K,N)/(N,K)；scale 缺省 shape 为 [k/gs, n]（transB 时 [n, k/gs]）
    ge::Format weightFormat = ge::FORMAT_ND;
    ge::DataType offsetDtype = ge::DT_FLOAT16;
    int64_t quantScaleSize = 1;          // quant_scale 元素数（1 per-tensor / n per-channel）
    vector<int64_t> offsetShapeOverride; // 非空时覆盖 antiquant_offset shape（缺省与 scale 同 shape）
    int64_t weightBatch = 1;             // A16W4：weight 逻辑形状前置的批次轴长度（>1 即带批次轴）
};

uint64_t ExpectedAswKey(bool transA, bool transB, bool hasBias, bool isBiasInt32 = false)
{
    // 与 kernel 侧 ASCENDC_TPL_SEL 一致的编码：MMAD_S8S4 + FIXPIPE_ANTIQUANT + ASW + PerChannel +
    // 无量化输入（quantType 取默认 PER_TENSOR）+ 无 offset + bias{有无 × dtype} + weight ND + relu
    return GET_TPL_TILING_KEY(FWQM_SOC_SUPPORT_MMAD_S8S4, FWQM_DEFAULT, FWQM_DEFAULT, FWQM_ALGO_FIXPIPE_ANTIQUANT,
                              FWQM_SUB_ALGO_ASW, FWQM_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2, 0, transA, transB,
                              FWQM_ANTIQUANT_TYPE_PER_CHANNEL, FWQM_QUANT_TYPE_PER_TENSOR, false, hasBias, isBiasInt32,
                              false, FWQM_FUSED_OPTYPE_RELU);
}

uint64_t ExpectedAswVcKey(bool transA, bool transB, uint64_t quantType, bool hasAntiQuantOffset, bool hasBias)
{
    // 与 kernel 侧 ASW-VC ASCENDC_TPL_SEL 一致的编码：MMAD_S8S4 + VECTOR_ANTIQUANT + ASW_VC + PerGroup +
    // quantType{NONE(y fp16)/PER_TENSOR/PER_CHANNEL(y int8)} + offset{有无} + bias{有无，fp16} + weight NZ + relu
    return GET_TPL_TILING_KEY(FWQM_SOC_SUPPORT_MMAD_S8S4, FWQM_DEFAULT, FWQM_DEFAULT, FWQM_ALGO_VECTOR_ANTIQUANT,
                              FWQM_SUB_ALGO_ASW_VC, FWQM_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2, 0, transA, transB,
                              FWQM_ANTIQUANT_TYPE_PER_GROUP, quantType, hasAntiQuantOffset, hasBias, false, true,
                              FWQM_FUSED_OPTYPE_RELU);
}

struct FusedTilingResult {
    ge::graphStatus ret = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0UL;
    bool tilingInvoked = false;
};

// 直接驱动模式：跳过 TilingFunc 的模板注册表分发，以指定 tiling 子类 DoTiling（覆盖 IsCapable 互斥）
enum class DirectTiling { kNone, kAsw, kIterbatch, kAswVc };

// 注意：TilingContextFaker 为栈上对象，出函数即销毁；
// tilingKey 等信息须在函数内读取，不得外泄 TilingContext 指针
FusedTilingResult RunFusedTiling(const FusedTilingParam& p, DirectTiling direct = DirectTiling::kNone)
{
    gert::StorageShape xShape;
    gert::StorageShape weightShape;
    gert::StorageShape antiQuantScaleShape;
    gert::StorageShape antiQuantOffsetShape;
    gert::StorageShape quantScaleShape;
    gert::StorageShape biasShape;
    gert::StorageShape outputShape({p.m, p.n}, {p.m, p.n});
    const bool isInt4 = p.weightDtype == ge::DT_INT4;
    const int64_t groupSize = p.groupSize;

    if (p.transA) {
        xShape.MutableStorageShape() = gert::Shape({p.k, p.m});
        xShape.MutableOriginShape() = gert::Shape({p.k, p.m});
    } else {
        xShape.MutableStorageShape() = gert::Shape({p.m, p.k});
        xShape.MutableOriginShape() = gert::Shape({p.m, p.k});
    }
    if (isInt4) {
        // NZ storage：非转置 [n1, k1, 16, 16]，转置 [k1, n1, 16, 16]；origin 2D
        const int64_t n1 = (p.n + kNzBlock - 1) / kNzBlock;
        const int64_t k1 = (p.k + kNzBlock - 1) / kNzBlock;
        const vector<int64_t> storage = p.transB ? vector<int64_t>{k1, n1, kNzBlock, kNzBlock} :
                                                   vector<int64_t>{n1, k1, kNzBlock, kNzBlock};
        const vector<int64_t> origin = p.transB ? vector<int64_t>{p.n, p.k} : vector<int64_t>{p.k, p.n};
        gert::Shape storageShape;
        gert::Shape originShape;
        if (p.weightBatch > 1) {
            originShape.AppendDim(p.weightBatch);
        }
        for (auto dim : storage) {
            storageShape.AppendDim(dim);
        }
        for (auto dim : origin) {
            originShape.AppendDim(dim);
        }
        weightShape.MutableStorageShape() = storageShape;
        weightShape.MutableOriginShape() = originShape;
    } else if (p.transB) {
        weightShape.MutableStorageShape() = gert::Shape({p.n, p.k});
        weightShape.MutableOriginShape() = gert::Shape({p.n, p.k});
    } else {
        weightShape.MutableStorageShape() = gert::Shape({p.k, p.n});
        weightShape.MutableOriginShape() = gert::Shape({p.k, p.n});
    }
    if (!p.scaleShape.empty()) {
        gert::Shape scaleShape;
        for (auto dim : p.scaleShape) {
            scaleShape.AppendDim(dim);
        }
        antiQuantScaleShape.MutableStorageShape() = scaleShape;
        antiQuantScaleShape.MutableOriginShape() = scaleShape;
    } else if (isInt4 && groupSize > 0) {
        const int64_t groupNum = p.k / groupSize;
        antiQuantScaleShape.MutableStorageShape() = p.transB ? gert::Shape({p.n, groupNum}) :
                                                               gert::Shape({groupNum, p.n});
        antiQuantScaleShape.MutableOriginShape() = antiQuantScaleShape.GetStorageShape();
    } else if (p.perChannelScale) {
        antiQuantScaleShape.MutableStorageShape() = gert::Shape({p.n});
        antiQuantScaleShape.MutableOriginShape() = gert::Shape({p.n});
    } else {
        antiQuantScaleShape.MutableStorageShape() = gert::Shape({1});
        antiQuantScaleShape.MutableOriginShape() = gert::Shape({1});
    }
    // antiquant_offset 缺省与 scale 同 shape
    antiQuantOffsetShape.MutableStorageShape() = antiQuantScaleShape.GetStorageShape();
    if (!p.offsetShapeOverride.empty()) {
        gert::Shape offsetShape;
        for (auto dim : p.offsetShapeOverride) {
            offsetShape.AppendDim(dim);
        }
        antiQuantOffsetShape.MutableStorageShape() = offsetShape;
    }
    quantScaleShape.MutableStorageShape() = gert::Shape({p.quantScaleSize});
    biasShape.MutableStorageShape() = gert::Shape({p.n});

    map<std::string, std::string> socInfos;
    map<std::string, std::string> aicoreSpec;
    map<std::string, std::string> intrinsics;
    GetPlatFormInfos(p.compileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    WeightQuantBatchMatmulV2CompileInfo compileInfo;
    std::string compileInfoStr = p.compileInfo;

    auto kernelHold = gert::KernelRunContextFaker()
                          .KernelIONum(2, 1)
                          .Inputs({compileInfoStr.data(), reinterpret_cast<void*>(&platformInfo)})
                          .Outputs({&compileInfo})
                          .Build();

    FusedTilingResult result;
    std::string opType("FusedWeightQuantMatMul");
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()) == nullptr) {
        return result;
    }
    auto rawTilingData = gert::TilingData::CreateCap(kTilingDataSize);
    if (rawTilingData == nullptr) {
        return result;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(kWorkspaceSize);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &weightShape, &antiQuantScaleShape,
                                    p.hasAntiQuantOffset ? &antiQuantOffsetShape : nullptr,
                                    p.hasQuantScale ? &quantScaleShape : nullptr, nullptr,
                                    p.hasBias ? &biasShape : nullptr})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .NodeInputTd(0, p.xDtype, ge::FORMAT_ND, p.xFormat)
                      .NodeInputTd(1, p.weightDtype, ge::FORMAT_ND, p.weightFormat)
                      .NodeInputTd(2, p.scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, p.offsetDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, p.biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, p.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"transpose_x", Ops::NN::AnyValue::CreateFrom<bool>(p.transA)},
                                  {"transpose_weight", Ops::NN::AnyValue::CreateFrom<bool>(p.transB)},
                                  {"antiquant_group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"fused_op_type", Ops::NN::AnyValue::CreateFrom<std::string>(p.fusedOpType)}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    map<std::string, std::string> socVersionInfos;
    socVersionInfos.insert(make_pair("Short_SoC_version", "RESERVED_VERSION"));

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    if (tilingParseFunc == nullptr ||
        tilingParseFunc(kernelHold.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return result;
    }
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    if (tilingFunc == nullptr) {
        return result;
    }
    result.tilingInvoked = true;
    if (direct == DirectTiling::kNone) {
        result.ret = tilingFunc(tilingContext);
    } else if (direct == DirectTiling::kAsw) {
        auto tiling = optiling::fused_weight_quant_mat_mul::FusedWeightQuantMatMulASWTiling(tilingContext);
        result.ret = tiling.DoTiling();
    } else if (direct == DirectTiling::kIterbatch) {
        auto tiling = optiling::fused_weight_quant_mat_mul::FusedWeightQuantMatMulIterbatchTiling(tilingContext);
        result.ret = tiling.DoTiling();
    } else {
        auto tiling = optiling::fused_weight_quant_mat_mul::FusedWeightQuantMatMulASWVCTiling(tilingContext);
        result.ret = tiling.DoTiling();
    }
    result.tilingKey = tilingContext->GetTilingKey();
    return result;
}
} // namespace

class TestFusedWeightQuantMatMulTiling : public testing::TestWithParam<FusedTilingParam> {};

TEST_P(TestFusedWeightQuantMatMulTiling, generalTest)
{
    auto param = GetParam();
    auto result = RunFusedTiling(param);
    ASSERT_TRUE(result.tilingInvoked) << param.caseName;
    if (!param.expectSuccess) {
        ASSERT_EQ(result.ret, ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(result.ret, ge::GRAPH_SUCCESS);
    auto tilingKey = result.tilingKey;
    // FUSED_OPTYPE 位（第 36 位，2bit 字段）编码 RELU(1)
    ASSERT_EQ((tilingKey >> kFusedOpTypeShift) & kFusedOpTypeMask, static_cast<uint64_t>(FWQM_FUSED_OPTYPE_RELU))
        << "tiling key: " << tilingKey;
    // bias dtype 位（第 34 位，IS_BIAS_INT32）：bias 为 INT32 时置 1（单 binary 双 dtype 由该位承载）
    bool isBiasInt32 = param.hasBias && param.biasDtype == ge::DT_INT32;
    ASSERT_EQ((tilingKey >> kIsBiasInt32Shift) & kIsBiasInt32Mask, static_cast<uint64_t>(isBiasInt32))
        << "tiling key: " << tilingKey;
    if (param.weightDtype == ge::DT_INT4) {
        // A16W4 由 ASW-VC 模板承接：校验 SUB_ALGORITHM/IS_WEIGHT_NZ 位与整体 key（host/kernel 编码一致性）
        ASSERT_EQ((tilingKey >> kSubAlgorithmShift) & kSubAlgorithmMask, static_cast<uint64_t>(FWQM_SUB_ALGO_ASW_VC))
            << "tiling key: " << tilingKey;
        ASSERT_EQ((tilingKey >> kIsWeightNzShift) & kIsWeightNzMask, 1UL) << "tiling key: " << tilingKey;
        const uint64_t quantType = param.yDtype != ge::DT_INT8 ?
                                       FWQM_QUANT_TYPE_NONE :
                                       (param.quantScaleSize == 1 ? FWQM_QUANT_TYPE_PER_TENSOR :
                                                                    FWQM_QUANT_TYPE_PER_CHANNEL);
        ASSERT_EQ(tilingKey,
                  ExpectedAswVcKey(param.transA, param.transB, quantType, param.hasAntiQuantOffset, param.hasBias))
            << "tiling key: " << tilingKey;
        return;
    }
    if (!param.transA && !param.transB) {
        // 2D 无 batch 场景由 ASW 模板承接，校验 key 与 ASCENDC_TPL_SEL 声明一致（host/kernel 编码一致性）
        ASSERT_EQ(tilingKey, ExpectedAswKey(param.transA, param.transB, param.hasBias, isBiasInt32))
            << "tiling key: " << tilingKey;
    }
}

// 正向：A16W4 pergroup（weight INT4 FRACTAL_NZ，scale FP16）× offset/bias/trans × y{fp16,int8}
static vector<FusedTilingParam> GenInt4PositiveCases()
{
    vector<FusedTilingParam> cases;
    auto makeInt4 = [](const char* name, int64_t m, int64_t k, int64_t n, int64_t groupSize) {
        FusedTilingParam p;
        p.caseName = name;
        p.m = m;
        p.k = k;
        p.n = n;
        p.groupSize = groupSize;
        p.weightDtype = ge::DT_INT4;
        p.weightFormat = ge::FORMAT_FRACTAL_NZ;
        p.scaleDtype = ge::DT_FLOAT16;
        p.scaleShape = {k / groupSize, n};
        return p;
    };
    cases.push_back(makeInt4("int4_basic_128_128_128_gs64", 128, 128, 128, 64));
    FusedTilingParam offset = makeInt4("int4_with_antiquant_offset", 128, 256, 128, 128);
    offset.hasAntiQuantOffset = true;
    cases.push_back(offset);
    FusedTilingParam bias = makeInt4("int4_with_bias_fp16", 128, 128, 128, 64);
    bias.hasBias = true;
    cases.push_back(bias);
    FusedTilingParam transA = makeInt4("int4_trans_a", 128, 128, 128, 64);
    transA.transA = true;
    cases.push_back(transA);
    FusedTilingParam transB = makeInt4("int4_trans_b", 128, 128, 128, 64);
    transB.transB = true;
    transB.scaleShape = {128, 128 / 64};
    cases.push_back(transB);
    cases.push_back(makeInt4("int4_llm_shape_3072_2048_4096_gs128", 3072, 2048, 4096, 128));
    // y INT8（子模式 c）：quant_scale 承载输出量化，仅 per-tensor (1,)
    FusedTilingParam yInt8PerTensor = makeInt4("int4_y_int8_quant_per_tensor", 128, 128, 128, 64);
    yInt8PerTensor.yDtype = ge::DT_INT8;
    yInt8PerTensor.hasQuantScale = true;
    yInt8PerTensor.quantScaleSize = 1;
    cases.push_back(yInt8PerTensor);
    return cases;
}

// 非法：A16W4 checker 收紧项全部拒绝
static vector<FusedTilingParam> GenInt4NegativeCases()
{
    vector<FusedTilingParam> cases;
    auto base = GenInt4PositiveCases().front(); // int4_basic_128_128_128_gs64
    base.expectSuccess = false;

    FusedTilingParam scaleUint64 = base;
    scaleUint64.caseName = "neg_int4_scale_uint64";
    scaleUint64.scaleDtype = ge::DT_UINT64;
    cases.push_back(scaleUint64);

    FusedTilingParam weightNd = base;
    weightNd.caseName = "neg_int4_weight_format_nd";
    weightNd.weightFormat = ge::FORMAT_ND;
    cases.push_back(weightNd);

    // 带批次轴的 weight：per-group scale/offset 不含批次轴，kernel 按 weight 批次偏移会越界，拒绝
    FusedTilingParam weightBatched = base;
    weightBatched.caseName = "neg_int4_weight_with_batch";
    weightBatched.weightBatch = 2;
    cases.push_back(weightBatched);

    FusedTilingParam groupSizeZero = base;
    groupSizeZero.caseName = "neg_int4_group_size_0";
    groupSizeZero.groupSize = 0;
    groupSizeZero.scaleShape = {128 / 64, 128}; // scale 形状合法，仅 group_size 属性非法
    cases.push_back(groupSizeZero);

    FusedTilingParam groupSizeUnaligned = base;
    groupSizeUnaligned.caseName = "neg_int4_group_size_not_aligned_48";
    groupSizeUnaligned.groupSize = 48;
    groupSizeUnaligned.scaleShape = {128 / 48 + 1, 128}; // ceil(128/48)
    cases.push_back(groupSizeUnaligned);

    FusedTilingParam groupSizeGeK = base;
    groupSizeGeK.caseName = "neg_int4_group_size_ge_k";
    groupSizeGeK.groupSize = 128;
    groupSizeGeK.scaleShape = {1, 128};
    cases.push_back(groupSizeGeK);

    FusedTilingParam scaleMismatch = base;
    scaleMismatch.caseName = "neg_int4_scale_shape_mismatch";
    scaleMismatch.scaleShape = {128}; // 1D per-channel 形状，不是 pergroup
    cases.push_back(scaleMismatch);

    FusedTilingParam offsetMismatch = base;
    offsetMismatch.caseName = "neg_int4_offset_shape_mismatch";
    offsetMismatch.hasAntiQuantOffset = true;
    offsetMismatch.offsetShapeOverride = {128, 128 / 64}; // 与 scale [k/gs, n] 转置，不一致
    cases.push_back(offsetMismatch);

    FusedTilingParam offsetDtype = base;
    offsetDtype.caseName = "neg_int4_offset_dtype_fp32";
    offsetDtype.hasAntiQuantOffset = true;
    offsetDtype.offsetDtype = ge::DT_FLOAT;
    cases.push_back(offsetDtype);

    FusedTilingParam biasInt32 = base;
    biasInt32.caseName = "neg_int4_bias_int32";
    biasInt32.hasBias = true;
    biasInt32.biasDtype = ge::DT_INT32;
    cases.push_back(biasInt32);

    FusedTilingParam yInt8NoQuant = base;
    yInt8NoQuant.caseName = "neg_int4_y_int8_without_quant_scale";
    yInt8NoQuant.yDtype = ge::DT_INT8;
    cases.push_back(yInt8NoQuant);

    FusedTilingParam quantBadSize = base;
    quantBadSize.caseName = "neg_int4_quant_scale_bad_size";
    quantBadSize.yDtype = ge::DT_INT8;
    quantBadSize.hasQuantScale = true;
    quantBadSize.quantScaleSize = 2;
    cases.push_back(quantBadSize);

    FusedTilingParam quantPerChannel = base;
    quantPerChannel.caseName = "neg_int4_quant_scale_per_channel";
    quantPerChannel.yDtype = ge::DT_INT8;
    quantPerChannel.hasQuantScale = true;
    quantPerChannel.quantScaleSize = 128;
    cases.push_back(quantPerChannel);

    FusedTilingParam yFp16WithQuant = base;
    yFp16WithQuant.caseName = "neg_int4_y_fp16_with_quant_scale";
    yFp16WithQuant.hasQuantScale = true;
    cases.push_back(yFp16WithQuant);

    FusedTilingParam xBf16 = base;
    xBf16.caseName = "neg_int4_x_bf16";
    xBf16.xDtype = ge::DT_BF16;
    cases.push_back(xBf16);

    return cases;
}

// 正向：A16W8 PerChannel × trans × bias{fp16,int32,无} × y{fp16,int8}
static vector<FusedTilingParam> GenPositiveCases()
{
    vector<FusedTilingParam> cases;
    cases.push_back({"basic_64_64_64_no_bias", 64, 64, 64, false});
    cases.push_back({"basic_64_64_64_bias_fp16", 64, 64, 64, true});
    cases.push_back({"basic_64_64_64_bias_int32", 64, 64, 64, true, ge::DT_INT32});
    cases.push_back({"trans_a_64_64_64", 64, 64, 64, false, ge::DT_FLOAT16, true, false});
    cases.push_back({"trans_b_64_64_64", 64, 64, 64, false, ge::DT_FLOAT16, false, true});
    cases.push_back({"trans_ab_bias_128_128_128", 128, 128, 128, true, ge::DT_FLOAT16, true, true});
    cases.push_back({"llm_shape_3072_2048_4096", 3072, 2048, 4096, false});
    cases.push_back({"llm_shape_bias_3072_2048_4096", 3072, 2048, 4096, true, ge::DT_FLOAT16});
    // y INT8（输出量化，合并编码契约）：key 值域与 y FP16 相同（y dtype 不参与 tiling key 编码，
    // VREQ8/REQ8 由 def dtype 组合层的 DTYPE_Y 承载）
    FusedTilingParam yInt8Basic;
    yInt8Basic.caseName = "y_int8_output_basic";
    yInt8Basic.yDtype = ge::DT_INT8;
    cases.push_back(yInt8Basic);
    FusedTilingParam yInt8Bias;
    yInt8Bias.caseName = "y_int8_output_bias_int32";
    yInt8Bias.hasBias = true;
    yInt8Bias.biasDtype = ge::DT_INT32;
    yInt8Bias.yDtype = ge::DT_INT8;
    cases.push_back(yInt8Bias);
    FusedTilingParam scaleRow;
    scaleRow.caseName = "per_channel_scale_1_n";
    scaleRow.scaleShape = {1, 64};
    cases.push_back(scaleRow);
    FusedTilingParam scaleColumn;
    scaleColumn.caseName = "per_channel_scale_n_1_trans_b";
    scaleColumn.transB = true;
    scaleColumn.scaleShape = {64, 1};
    cases.push_back(scaleColumn);
    return cases;
}

// 非法：checker 收紧项全部拒绝
static vector<FusedTilingParam> GenNegativeCases()
{
    vector<FusedTilingParam> cases;
    FusedTilingParam base; // 默认合法
    base.expectSuccess = false;

    FusedTilingParam bf16 = base;
    bf16.caseName = "neg_x_bf16";
    bf16.xDtype = ge::DT_BF16;
    cases.push_back(bf16);

    FusedTilingParam w4 = base;
    w4.caseName = "neg_weight_int4";
    w4.weightDtype = ge::DT_INT4;
    cases.push_back(w4);

    FusedTilingParam fp32Scale = base;
    fp32Scale.caseName = "neg_scale_fp32";
    fp32Scale.scaleDtype = ge::DT_FLOAT;
    cases.push_back(fp32Scale);

    FusedTilingParam yBf16 = base;
    yBf16.caseName = "neg_y_bf16";
    yBf16.yDtype = ge::DT_BF16;
    cases.push_back(yBf16);

    FusedTilingParam biasFp32 = base;
    biasFp32.caseName = "neg_bias_fp32";
    biasFp32.hasBias = true;
    biasFp32.biasDtype = ge::DT_FLOAT;
    cases.push_back(biasFp32);

    FusedTilingParam perGroup = base;
    perGroup.caseName = "neg_group_size_128";
    perGroup.groupSize = kUnsupportedGroupSize;
    cases.push_back(perGroup);

    FusedTilingParam perTensor = base;
    perTensor.caseName = "neg_per_tensor_scale";
    perTensor.perChannelScale = false;
    cases.push_back(perTensor);

    FusedTilingParam invalidScaleLayout = base;
    invalidScaleLayout.caseName = "neg_per_channel_scale_invalid_2d_layout";
    invalidScaleLayout.scaleShape = {2, 32};
    cases.push_back(invalidScaleLayout);

    FusedTilingParam offset = base;
    offset.caseName = "neg_antiquant_offset";
    offset.hasAntiQuantOffset = true;
    cases.push_back(offset);

    FusedTilingParam quant = base;
    quant.caseName = "neg_quant_scale";
    quant.hasQuantScale = true;
    cases.push_back(quant);

    FusedTilingParam gelu = base;
    gelu.caseName = "neg_fused_op_type_gelu";
    gelu.fusedOpType = "gelu";
    cases.push_back(gelu);

    FusedTilingParam nonS8S4 = base;
    nonS8S4.caseName = "neg_platform_without_s8s4";
    nonS8S4.compileInfo = kNonS8S4CompileInfo;
    cases.push_back(nonS8S4);

    FusedTilingParam xNz = base;
    xNz.caseName = "neg_x_format_fractal_nz";
    xNz.xFormat = ge::FORMAT_FRACTAL_NZ;
    cases.push_back(xNz);

    FusedTilingParam weightNz = base;
    weightNz.caseName = "neg_weight_format_fractal_nz";
    weightNz.weightFormat = ge::FORMAT_FRACTAL_NZ;
    cases.push_back(weightNz);
    return cases;
}

INSTANTIATE_TEST_CASE_P(FusedWeightQuantMatMulPositive, TestFusedWeightQuantMatMulTiling,
                        testing::ValuesIn(GenPositiveCases()));
INSTANTIATE_TEST_CASE_P(FusedWeightQuantMatMulNegative, TestFusedWeightQuantMatMulTiling,
                        testing::ValuesIn(GenNegativeCases()));
INSTANTIATE_TEST_CASE_P(FusedWeightQuantMatMulInt4Positive, TestFusedWeightQuantMatMulTiling,
                        testing::ValuesIn(GenInt4PositiveCases()));
INSTANTIATE_TEST_CASE_P(FusedWeightQuantMatMulInt4Negative, TestFusedWeightQuantMatMulTiling,
                        testing::ValuesIn(GenInt4NegativeCases()));

TEST(TestFusedWeightQuantMatMulTilingParse, MissingPlatformInfoPreservesCompileInfo)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedWeightQuantMatMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);

    WeightQuantBatchMatmulV2CompileInfo compileInfo{};
    compileInfo.aicNum = 17U;
    compileInfo.aivNum = 34U;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::string compileInfoStr = "{}";
    // Build a valid parse context before removing its platform input.
    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({compileInfoStr.data(), &platformInfo})
                      .Outputs({&compileInfo})
                      .Build();
    auto context = holder.GetContext<gert::TilingParseContext>();
    auto kernelContext = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(kernelContext, nullptr);
    ASSERT_EQ(context->GetPlatformInfo(), &platformInfo);
    ASSERT_NE(kernelContext->MutableInput(1), nullptr);
    kernelContext->MutableInput(1)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(context->GetCompiledInfo<WeightQuantBatchMatmulV2CompileInfo>(), &compileInfo);

    EXPECT_EQ(impl->tiling_parse(kernelContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.aicNum, 17U);
    EXPECT_EQ(compileInfo.aivNum, 34U);
}

// 直接驱动 ASW tiling 子类，覆盖 GetFusedShapeAttrsInfo（融合属性解析）与 GetTilingKey：
// 在 faker 存活作用域内构造子类并 DoTiling，校验其 GetTilingKey 编码
TEST(TestFusedWeightQuantMatMulTilingDirect, DirectDoTiling)
{
    // 通用框架路径（TilingFunc -> 模板注册表）已由 generalTest 覆盖；
    // 此处复用同一 faker 流程，构造后直接以 ASW 子类 DoTiling 并断言 key
    FusedTilingParam p;
    p.m = 64;
    p.k = 64;
    p.n = 64;
    auto result = RunFusedTiling(p, DirectTiling::kAsw);
    ASSERT_EQ(result.ret, ge::GRAPH_SUCCESS);
    ASSERT_EQ(result.tilingKey, ExpectedAswKey(false, false, false)) << "tiling key: " << result.tilingKey;
}

// 模板互斥：A16W4 pergroup 仅由 ASW-VC 承接（ASW/ITERBATCH 的 IsCapable 拒绝，返回 PARAM_INVALID）；
// A16W8 PerChannel 仅由 ASW/ITERBATCH 承接（ASW-VC 的 IsCapable 拒绝）
TEST(TestFusedWeightQuantMatMulTilingDirect, DirectDoTilingInt4AswVc)
{
    FusedTilingParam int4 = GenInt4PositiveCases().front();
    auto aswVc = RunFusedTiling(int4, DirectTiling::kAswVc);
    ASSERT_EQ(aswVc.ret, ge::GRAPH_SUCCESS);
    ASSERT_EQ(aswVc.tilingKey, ExpectedAswVcKey(false, false, FWQM_QUANT_TYPE_NONE, false, false))
        << "tiling key: " << aswVc.tilingKey;
    EXPECT_EQ(RunFusedTiling(int4, DirectTiling::kAsw).ret, ge::GRAPH_PARAM_INVALID);
    EXPECT_EQ(RunFusedTiling(int4, DirectTiling::kIterbatch).ret, ge::GRAPH_PARAM_INVALID);

    FusedTilingParam int8 = GenPositiveCases().front();
    EXPECT_EQ(RunFusedTiling(int8, DirectTiling::kAswVc).ret, ge::GRAPH_PARAM_INVALID);
}
