/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_v3_tiling_infer_grad_rar_split_core_r0.cpp
 * \brief Inference RAR template that splits R0 across cores. It complements the split-core-R1 template: when
 *        R1 is too short to fill the cores (NCHW with N=1, for example) and the A axis is too small to split,
 *        R0 is the only axis left that carries the data volume.
 */

#include "batch_norm_grad_v3_tiling.h"
#include "batch_norm_grad_v3_tiling_infer_grad.h"
#include "op_api/op_util.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;

namespace optiling {
// Tiling阶段框架契约类失败(框架对象为空/平台信息异常/策略失败)统一上报EZ1008, 不再生成E89999/EZ9999内部码
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "BatchNormGradV3", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

static constexpr uint64_t BATCH_NORM_GRAD_V3_RAR_SPLIT_CORE_R0_TILING_KEY = BNG_V3_INFER_GRAD_RAR_SPLIT_CORE_R0_KEY;
static constexpr int64_t A_SPLIT_CORE_TEMPLATE_ENABLE_FACTOR = 4; // a > usedCore/4 走A分核
static constexpr int64_t FULL_LOAD_ENABLE_FACTOR = 5;             // R1*R0 元素数 < UB/5 时不走跨核模板
static constexpr int64_t MIN_R0_TILES_PER_CORE = 4; // 每核至少要拿到这么多 block 对齐的 R0 片段
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t CONST_ONE = 1;
static constexpr int64_t CONST_TWO = 2;
static constexpr int32_t ULONG_BIT_LEN = 64;
static constexpr int64_t CACHE_BUFFER_COUNT_MAX = 63; // 按int64最大值代入计算
static constexpr int64_t CACHE_TENSOR_NUM = 2;        // dbeta、dgamma 各一份二分 cache
static constexpr int64_t FLOAT32_BYTES = 4;
static constexpr int64_t FLOAT16_BYTES = 2;
static constexpr int64_t SMALL_SHAPES_STG0 = 4;
static constexpr int64_t BIG_SHAPES_STG0 = 2;
static constexpr int64_t SMALL_SHAPES_STG2 = 5;
static constexpr int64_t BIG_SHAPES_STG2 = 3;
static constexpr int64_t REDUCE_TMP_BUF_NUM_FP16 = 2;
static constexpr int64_t REDUCE_TMP_BUF_NUM_FP32 = 1;
static constexpr size_t BNG_WORKSPACE_RESERVED = 16 * 1024 * 1024 * 2;

namespace {
// 一个核的 R0 段在核内的切分结果。主核与尾核各算一份，尾核的 R0 段更短。
struct CoreR0Tiles {
    int64_t r0Inner{0};       // 一次 UB 处理的 R0 元素数
    int64_t r0Outer{0};       // 核内 R0 循环次数
    int64_t r0Tail{0};        // 最后一次的 R0 元素数
    int64_t r0TailAligned{0}; // 最后一次对齐到 block 的 R0 元素数
};

CoreR0Tiles CalcCoreR0Tiles(int64_t coreR0Len, int64_t factorMax, int64_t dyBaseLen)
{
    CoreR0Tiles tiles;
    const int64_t r0FactorMax = Ops::Base::CeilDiv(coreR0Len, dyBaseLen);
    const int64_t r0Factor = factorMax <= r0FactorMax ? factorMax : r0FactorMax;
    tiles.r0Inner = r0Factor * dyBaseLen;
    tiles.r0Outer = Ops::Base::CeilDiv(coreR0Len, tiles.r0Inner);
    tiles.r0Tail = coreR0Len - (tiles.r0Outer - CONST_ONE) * tiles.r0Inner;
    tiles.r0TailAligned = Ops::Base::CeilAlign(tiles.r0Tail, dyBaseLen);
    return tiles;
}
} // namespace

class BatchNormGradV3InferGradRARSplitCoreR0 : public BatchNormGradV3InferGradTilingBase {
public:
    explicit BatchNormGradV3InferGradRARSplitCoreR0(gert::TilingContext* context)
        : BatchNormGradV3InferGradTilingBase(context, tilingData_.baseTilingData)
    {}

protected:
    bool IsCapable() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus DoOpTilingStage0();
    ge::graphStatus DoOpTilingStage1();
    ge::graphStatus DoOpTilingStage2();
    int64_t ComputeBinaryAddParams(int64_t fusedR, int64_t lastCoreFusedR);
    int64_t GetCacheID(const int64_t idx);
    BatchNormGradV3InferGradRARSplitCoreR0TilingData tilingData_;

    int64_t usedCoreNums_{0};
    int64_t blockFp32Nums_{0};
    int64_t blockFp16Nums_{0};

    int64_t r0CoreInner_{0};
    int64_t r0CoreTail_{0};
    int64_t aDimAligned_{0};
    int64_t dyDtypeSize_{0};
    int64_t dyBaseLen_{0};
};

bool BatchNormGradV3InferGradRARSplitCoreR0::IsCapable()
{
    // dx alone keeps using the inference dx-only templates.
    if (!WantsParameterGradients()) {
        return false;
    }
    // 走RA模板
    if (r0Dim == CONST_ONE) {
        return false;
    }

    // a轴开核大于1/4：A 轴已经能把核开满，交给按 A 分核的模板
    if (aDim > static_cast<int64_t>(coreNum) / A_SPLIT_CORE_TEMPLATE_ENABLE_FACTOR) {
        OP_LOGD(context_->GetNodeName(), "RAR split core R0 template not support shape: (%ld, %ld, %ld), aDim > %ld",
                r1Dim, aDim, r0Dim, static_cast<int64_t>(coreNum) / A_SPLIT_CORE_TEMPLATE_ENABLE_FACTOR);
        return false;
    }

    // R1 够分核时交给切 R1 模板（优先级 80020 更早），两者互补
    if (r1Dim >= static_cast<int64_t>(coreNum)) {
        OP_LOGD(context_->GetNodeName(), "RAR split core R0 template not support shape: (%ld, %ld, %ld), r1Dim >= %ld",
                r1Dim, aDim, r0Dim, static_cast<int64_t>(coreNum));
        return false;
    }

    // 剔除全载场景：全载装得下时不要抢它的 shape。这里按 R1*R0 元素数 < UB/5 判断，小归约连同让给
    // 全载及其后的模板。切 R1 模板已改为直接按全载 UB 预算判断（见其 IsCapable），两者此处判据不同。
    if (ubSize > 0 &&
        static_cast<uint64_t>(r1Dim) <= (ubSize - 1) / FULL_LOAD_ENABLE_FACTOR / static_cast<uint64_t>(r0Dim)) {
        OP_LOGD(context_->GetNodeName(),
                "RAR split core R0 template not support shape: (%ld, %ld, %ld), r0Dim * r1Dim < %ld", r1Dim, aDim,
                r0Dim, ubSize / FULL_LOAD_ENABLE_FACTOR);
        return false;
    }

    // R0 太短时跨核归约的固定开销会吃掉收益，留给核内切分的模板
    const int64_t dyBaseLen = dyDtype == ge::DT_FLOAT ? blockSize / FLOAT32_BYTES : blockSize / FLOAT16_BYTES;
    if (dyBaseLen <= 0 || r0Dim < static_cast<int64_t>(coreNum) * dyBaseLen * MIN_R0_TILES_PER_CORE) {
        OP_LOGD(context_->GetNodeName(), "RAR split core R0 template not support shape: (%ld, %ld, %ld), r0Dim < %ld",
                r1Dim, aDim, r0Dim, static_cast<int64_t>(coreNum) * dyBaseLen * MIN_R0_TILES_PER_CORE);
        return false;
    }

    return true;
}

ge::graphStatus BatchNormGradV3InferGradRARSplitCoreR0::DoOpTiling()
{
    blockFp32Nums_ = blockSize / FLOAT32_BYTES;
    blockFp16Nums_ = blockSize / FLOAT16_BYTES;

    dyDtypeSize_ = dyDtype == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
    dyBaseLen_ = dyDtype == ge::DT_FLOAT ? blockFp32Nums_ : blockFp16Nums_;

    // 每核的 R0 段长向上对齐到 block：核起点 dyOffset = blkIdx * r0CoreInner 落在 32B 对齐地址上，
    // copy-in/out 不必走非对齐路径。对齐只会让尾核更短，usedCoreNums 不会超过 coreNum。
    r0CoreInner_ = Ops::Base::CeilAlign(Ops::Base::CeilDiv(r0Dim, static_cast<int64_t>(coreNum)), dyBaseLen_);
    usedCoreNums_ = Ops::Base::CeilDiv(r0Dim, r0CoreInner_);
    r0CoreTail_ = r0Dim - r0CoreInner_ * (usedCoreNums_ - CONST_ONE);

    aDimAligned_ = Ops::Base::CeilAlign(aDim, blockFp32Nums_);

    OP_TILING_CHECK(DoOpTilingStage0() != ge::GRAPH_SUCCESS, , return ge::GRAPH_PARAM_INVALID);
    OP_TILING_CHECK(DoOpTilingStage1() != ge::GRAPH_SUCCESS, , return ge::GRAPH_PARAM_INVALID);
    OP_TILING_CHECK(DoOpTilingStage2() != ge::GRAPH_SUCCESS, , return ge::GRAPH_PARAM_INVALID);

    tilingData_.set_r1Dim(r1Dim);
    tilingData_.set_aDim(aDim);
    tilingData_.set_aDimAligned(aDimAligned_);
    tilingData_.set_r0Dim(r0Dim);
    tilingData_.set_usedCoreNums(usedCoreNums_);
    tilingData_.set_r0CoreInner(r0CoreInner_);
    tilingData_.set_r0CoreTail(r0CoreTail_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradV3InferGradRARSplitCoreR0::DoOpTilingStage0()
{
    const int64_t aInnerAligned = blockFp32Nums_;
    int64_t cacheBufferCount = CACHE_BUFFER_COUNT_MAX;

    // 计算公式与切 R1 模板一致: ubsize >= r0Inner * r1Inner * aInner * (sizeof(dy) * DOUBLE_BUFFER *
    // BIG_SHAPES_STG0 + reduceTmpBufNum*sizeof(float)) + aInnerAligned * sizeof(float) * DOUBLE_BUFFER *
    // SMALL_SHAPES_STG0 + CACHE_TENSOR_NUM * cacheBufferCount
    const int64_t reduceTmpBufNum = dyDtype == ge::DT_FLOAT ? REDUCE_TMP_BUF_NUM_FP32 : REDUCE_TMP_BUF_NUM_FP16;
    const int64_t factorMax = (static_cast<int64_t>(ubSize) -
                               aInnerAligned * FLOAT32_BYTES *
                                   (DOUBLE_BUFFER * SMALL_SHAPES_STG0 + CACHE_TENSOR_NUM * cacheBufferCount)) /
                              dyBaseLen_ /
                              (DOUBLE_BUFFER * dyDtypeSize_ * BIG_SHAPES_STG0 + reduceTmpBufNum * FLOAT32_BYTES);

    OP_TILING_CHECK(factorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "factorMax in stage0 is %ld .",
                            r1Dim, aDim, r0Dim, factorMax),
                    return ge::GRAPH_PARAM_INVALID);

    // 核内切 R0：主核与尾核各算一份
    const CoreR0Tiles mainTiles = CalcCoreR0Tiles(r0CoreInner_, factorMax, dyBaseLen_);
    const CoreR0Tiles lastTiles = CalcCoreR0Tiles(r0CoreTail_, factorMax, dyBaseLen_);

    // 核内切 R1：R1 全量参与，所有核一致
    const int64_t r1FactorMax = factorMax / (mainTiles.r0Inner / dyBaseLen_);
    OP_TILING_CHECK(r1FactorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "r1 factorMax in stage0 is %ld .",
                            r1Dim, aDim, r0Dim, r1FactorMax),
                    return ge::GRAPH_PARAM_INVALID);
    const int64_t r1Inner = r1FactorMax <= r1Dim ? r1FactorMax : r1Dim;
    const int64_t r1Outer = Ops::Base::CeilDiv(r1Dim, r1Inner);
    const int64_t r1Tail = r1Dim - (r1Outer - CONST_ONE) * r1Inner;

    const int64_t fusedR = mainTiles.r0Outer * r1Outer;
    const int64_t lastCoreFusedR = lastTiles.r0Outer * r1Outer;
    cacheBufferCount = ComputeBinaryAddParams(fusedR, lastCoreFusedR);

    OP_LOGD(context_->GetNodeName(),
            "BatchNormGradV3 R0 split core template Stage0, r0Outer: %ld, lastCoreR0Outer: %ld, r1Outer: %ld, "
            "cache buffer count: %ld.",
            mainTiles.r0Outer, lastTiles.r0Outer, r1Outer, cacheBufferCount);

    // 切a, 取（aInner + (blockFp32Nums_ -1)) == aAligned 简化计算。按主核的 r0Inner 估容量，尾核只会更小。
    const int64_t aInnerMax = (static_cast<int64_t>(ubSize) -
                               (blockFp32Nums_ - CONST_ONE) * FLOAT32_BYTES *
                                   (DOUBLE_BUFFER * SMALL_SHAPES_STG0 + CACHE_TENSOR_NUM * cacheBufferCount)) /
                              (mainTiles.r0Inner * r1Inner *
                                   (dyDtypeSize_ * DOUBLE_BUFFER * BIG_SHAPES_STG0 + reduceTmpBufNum * FLOAT32_BYTES) +
                               (DOUBLE_BUFFER * SMALL_SHAPES_STG0 + CACHE_TENSOR_NUM * cacheBufferCount + CONST_TWO) *
                                   FLOAT32_BYTES);

    OP_TILING_CHECK(aInnerMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "aInnerMax in stage0 is %ld .",
                            r1Dim, aDim, r0Dim, aInnerMax),
                    return ge::GRAPH_PARAM_INVALID);

    const int64_t aInner = aInnerMax < aDim ? aInnerMax : aDim;
    const int64_t aInnerAlignedCur = Ops::Base::CeilAlign(aInner, blockFp32Nums_);
    const int64_t aOuter = Ops::Base::CeilDiv(aDim, aInner);
    const int64_t aTail = aDim - (aOuter - CONST_ONE) * aInner;

    tilingData_.set_r0InnerStg0(mainTiles.r0Inner);
    tilingData_.set_r0OuterStg0(mainTiles.r0Outer);
    tilingData_.set_r0TailStg0(mainTiles.r0Tail);
    tilingData_.set_r0TailAlignedStg0(mainTiles.r0TailAligned);
    tilingData_.set_lastCoreR0InnerStg0(lastTiles.r0Inner);
    tilingData_.set_lastCoreR0OuterStg0(lastTiles.r0Outer);
    tilingData_.set_lastCoreR0TailStg0(lastTiles.r0Tail);
    tilingData_.set_lastCoreR0TailAlignedStg0(lastTiles.r0TailAligned);
    tilingData_.set_r1InnerStg0(r1Inner);
    tilingData_.set_r1OuterStg0(r1Outer);
    tilingData_.set_r1TailStg0(r1Tail);
    tilingData_.set_aInnerStg0(aInner);
    tilingData_.set_aInnerAlignedStg0(aInnerAlignedCur);
    tilingData_.set_aOuterStg0(aOuter);
    tilingData_.set_aTailStg0(aTail);

    return ge::GRAPH_SUCCESS;
}

int64_t BatchNormGradV3InferGradRARSplitCoreR0::GetCacheID(const int64_t idx)
{
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

int64_t BatchNormGradV3InferGradRARSplitCoreR0::ComputeBinaryAddParams(int64_t fusedR, int64_t lastCoreFusedR)
{
    // 计算最接近binAddRTotalLoop_的2^k
    int64_t binAddBasicBlockLoop = fusedR > 1 ? (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(fusedR - CONST_ONE))) : 0;
    int64_t mainFoldCount = fusedR - binAddBasicBlockLoop;
    int64_t binAddCacheBufferCount = CONST_ONE;
    int64_t binAddResultCacheID = 0;
    if (binAddBasicBlockLoop != 0) {
        binAddCacheBufferCount = ULONG_BIT_LEN - __builtin_clzl(binAddBasicBlockLoop);
        binAddResultCacheID = GetCacheID(binAddBasicBlockLoop - CONST_ONE);
    }

    int64_t lastCoreBinAddBasicBlockLoop = lastCoreFusedR > 1 ? (1L << (ULONG_BIT_LEN - CONST_ONE -
                                                                        __builtin_clzl(lastCoreFusedR - CONST_ONE))) :
                                                                0;
    int64_t lastCoreMainFoldCount = lastCoreFusedR - lastCoreBinAddBasicBlockLoop;
    int64_t lastCoreBinAddResultCacheID = 0;
    if (lastCoreBinAddBasicBlockLoop != 0) {
        lastCoreBinAddResultCacheID = GetCacheID(lastCoreBinAddBasicBlockLoop - CONST_ONE);
    }

    tilingData_.set_binAddBasicBlockLoop(binAddBasicBlockLoop);
    tilingData_.set_binAddMainFoldCount(mainFoldCount);
    tilingData_.set_binAddCacheBufferCount(binAddCacheBufferCount);
    tilingData_.set_binAddResultCacheID(binAddResultCacheID);

    tilingData_.set_lastCoreBinAddBasicBlockLoop(lastCoreBinAddBasicBlockLoop);
    tilingData_.set_lastCoreBinAddMainFoldCount(lastCoreMainFoldCount);
    tilingData_.set_lastCoreBinAddResultCacheID(lastCoreBinAddResultCacheID);

    return binAddCacheBufferCount;
}

ge::graphStatus BatchNormGradV3InferGradRARSplitCoreR0::DoOpTilingStage1()
{
    const int64_t weightDtypeSize = weightDtype == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
    const int64_t weightBaseLen = weightDtype == ge::DT_FLOAT ? blockFp32Nums_ : blockFp16Nums_;

    // 计算公式与切 R1 模板一致，跨核归约的输入是每核一段的 FP32 部分和
    const int64_t factorMax = ubSize / (DOUBLE_BUFFER * weightBaseLen *
                                            (CONST_TWO * FLOAT32_BYTES * usedCoreNums_ + CONST_TWO * FLOAT32_BYTES +
                                             CONST_TWO * weightDtypeSize) +
                                        weightBaseLen * FLOAT32_BYTES);

    OP_TILING_CHECK(factorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "factorMax in stage1 is %ld .",
                            r1Dim, aDim, r0Dim, factorMax),
                    return ge::GRAPH_PARAM_INVALID);

    const int64_t aFactorMax = Ops::Base::CeilDiv(aDim, weightBaseLen);
    const int64_t aFactor = factorMax <= aFactorMax ? factorMax : aFactorMax;
    const int64_t aInner = aFactor * weightBaseLen;
    const int64_t aOuter = Ops::Base::CeilDiv(aDim, aInner);
    const int64_t aTail = aDim - (aOuter - CONST_ONE) * aInner;

    OP_LOGD(context_->GetNodeName(),
            "BatchNormGradV3 R0 split core template Stage1, weightBaseLen: %ld, aFactor: %ld, aInner: %ld.",
            weightBaseLen, aFactor, aInner);

    tilingData_.set_aInnerStg1(aInner);
    tilingData_.set_aOuterStg1(aOuter);
    tilingData_.set_aTailStg1(aTail);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradV3InferGradRARSplitCoreR0::DoOpTilingStage2()
{
    const int64_t aInnerAligned = blockFp32Nums_;

    // 计算公式: ubsize >= r0Inner * r1Inner * aInner * sizeof(DTYPE_DY) * DOUBLE_BUFFER * 3 + aInnerAligned
    // * sizeof(float) * DOUBLE_BUFFER * 5 切r0
    const int64_t factorMax = (static_cast<int64_t>(ubSize) -
                               aInnerAligned * FLOAT32_BYTES * DOUBLE_BUFFER * SMALL_SHAPES_STG2) /
                              dyBaseLen_ / (DOUBLE_BUFFER * dyDtypeSize_ * BIG_SHAPES_STG2);

    OP_TILING_CHECK(factorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "factorMax in stage2 is %ld .",
                            r1Dim, aDim, r0Dim, factorMax),
                    return ge::GRAPH_PARAM_INVALID);

    const CoreR0Tiles mainTiles = CalcCoreR0Tiles(r0CoreInner_, factorMax, dyBaseLen_);
    const CoreR0Tiles lastTiles = CalcCoreR0Tiles(r0CoreTail_, factorMax, dyBaseLen_);

    const int64_t r1FactorMax = factorMax / (mainTiles.r0Inner / dyBaseLen_);
    OP_TILING_CHECK(r1FactorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "r1 factorMax in stage2 is %ld .",
                            r1Dim, aDim, r0Dim, r1FactorMax),
                    return ge::GRAPH_PARAM_INVALID);
    const int64_t r1Inner = r1FactorMax <= r1Dim ? r1FactorMax : r1Dim;
    const int64_t r1Outer = Ops::Base::CeilDiv(r1Dim, r1Inner);
    const int64_t r1Tail = r1Dim - (r1Outer - CONST_ONE) * r1Inner;

    // 切a, 取(aInner + (blockFp32Nums_ -1)) == aAligned 简化计算
    const int64_t aInnerMax = (static_cast<int64_t>(ubSize) -
                               (blockFp32Nums_ - CONST_ONE) * FLOAT32_BYTES * DOUBLE_BUFFER * SMALL_SHAPES_STG2) /
                              (mainTiles.r0Inner * r1Inner * DOUBLE_BUFFER * BIG_SHAPES_STG2 * dyDtypeSize_ +
                               FLOAT32_BYTES * DOUBLE_BUFFER * SMALL_SHAPES_STG2);

    OP_TILING_CHECK(aInnerMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "BatchNormGradV3 RAR R0 split core template is not capable. Shape (%ld, %ld, %ld), "
                            "aInnerMax in stage2 is %ld .",
                            r1Dim, aDim, r0Dim, aInnerMax),
                    return ge::GRAPH_PARAM_INVALID);

    const int64_t aInner = aInnerMax < aDim ? aInnerMax : aDim;
    const int64_t aInnerAlignedCur = Ops::Base::CeilAlign(aInner, blockFp32Nums_);
    const int64_t aOuter = Ops::Base::CeilDiv(aDim, aInner);
    const int64_t aTail = aDim - (aOuter - CONST_ONE) * aInner;

    tilingData_.set_r0InnerStg2(mainTiles.r0Inner);
    tilingData_.set_r0OuterStg2(mainTiles.r0Outer);
    tilingData_.set_r0TailStg2(mainTiles.r0Tail);
    tilingData_.set_r0TailAlignedStg2(mainTiles.r0TailAligned);
    tilingData_.set_lastCoreR0InnerStg2(lastTiles.r0Inner);
    tilingData_.set_lastCoreR0OuterStg2(lastTiles.r0Outer);
    tilingData_.set_lastCoreR0TailStg2(lastTiles.r0Tail);
    tilingData_.set_lastCoreR0TailAlignedStg2(lastTiles.r0TailAligned);
    tilingData_.set_r1InnerStg2(r1Inner);
    tilingData_.set_r1OuterStg2(r1Outer);
    tilingData_.set_r1TailStg2(r1Tail);
    tilingData_.set_aInnerStg2(aInner);
    tilingData_.set_aInnerAlignedStg2(aInnerAlignedCur);
    tilingData_.set_aOuterStg2(aOuter);
    tilingData_.set_aTailStg2(aTail);

    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormGradV3InferGradRARSplitCoreR0::GetTilingKey() const
{
    return BATCH_NORM_GRAD_V3_RAR_SPLIT_CORE_R0_TILING_KEY;
}

ge::graphStatus BatchNormGradV3InferGradRARSplitCoreR0::GetWorkspaceSize()
{
    // 每核一段 FP32 的 dbeta/dgamma 部分和，跨核归约后写回 GM
    workspaceSize_ = BNG_WORKSPACE_RESERVED + usedCoreNums_ * aDimAligned_ * FLOAT32_BYTES * CONST_TWO;

    OP_LOGI(context_->GetNodeName(), "Workspace size: %ld", workspaceSize_);

    size_t* workspaces = context_->GetWorkspaceSizes(CONST_ONE);
    OP_CHECK_IF(workspaces == nullptr,
                ReportTilingStageError(context_->GetNodeName(),
                                       "PostTiling: GetWorkspaceSizes(1) returned null; required output-slot count is "
                                       "1. Check the TilingContext construction, not the user device allocation"),
                return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradV3InferGradRARSplitCoreR0::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    context_->SetScheduleMode(CONST_ONE); // Set to batch mode, all cores start simultaneously
    tilingData_.set_outputMask(outputMask_);
    tilingData_.set_epsilon(epsilon_);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("BatchNormGradV3", BatchNormGradV3InferGradRARSplitCoreR0,
                         BNG_V3_INFER_GRAD_RAR_SPLIT_CORE_R0_PRIORITY);

} // namespace optiling
