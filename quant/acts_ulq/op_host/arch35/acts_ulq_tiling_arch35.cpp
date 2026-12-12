/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsULQ Host Tiling：REGISTER_NONE_TILING（tilingKey 恒 0，dtype 匹配由注册的二进制变体完成）；
// 线性扁平切分 + 恒双缓冲（tileLength 按逐元素 UB 份额反推）+ AIV 多核均摊
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../../op_kernel/arch35/acts_ulq_tiling_data.h"

#include <string>

namespace optiling {

// 编译信息：coreNum/ubSize 运行时平台查询（TilingParse 模板契约：必须定义）
struct ActsULQCompileInfo {
    int64_t coreNum = 0;
    uint64_t ubSize = 0;
};

constexpr uint32_t ALIGN_ELEM = 128U; // 主 tile 128 元素对齐（向量对齐下限）
// kernel 的 clampBuf 固定占用 128B；另预留 128B，避免主体 tile 占满 UB
constexpr uint64_t UB_RESERVED_BYTES = 256U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr size_t WS_SYS_SIZE = 0U;

// 逐元素 UB 份额（字节/元素，恒双缓冲口径）：
// fp32·浮点 mask=24；fp32·BOOL mask=18；fp16·浮点 mask=26；fp16·BOOL mask=20
static uint32_t BytesPerElement(bool isFp16, bool maskBool)
{
    if (isFp16) {
        return maskBool ? 20U : 26U; // fp16：BOOL mask / 浮点 mask
    }
    return maskBool ? 18U : 24U; // fp32：BOOL mask / 浮点 mask
}

// 获取平台信息：ubSize / AIV 核数（运行时查询，禁止硬编码）
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum <= 0, OP_LOGE(context, "coreNum is invalid: %ld", static_cast<long>(*coreNum)),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize <= UB_RESERVED_BYTES,
                OP_LOGE(context, "ubSize must be greater than 256, got %llu", static_cast<unsigned long long>(*ubSize)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

class ActsULQTiling {
public:
    explicit ActsULQTiling(gert::TilingContext* context, uint64_t ubSize, int64_t coreNum)
        : ctx_(context), coreNum_(coreNum), ubSize_(ubSize)
    {}

    ge::graphStatus DoTiling()
    {
        // ---- 校验四段式：段1 x 校验（dtype 白名单+元素总数域）→ 段2 clamp 标量（dtype 一致+numel==1）
        // → 段3 输出 dtype+输出 numel==x numel → 段4 attr 值域 ----
        ge::DataType xDtype = ge::DT_UNDEFINED;
        int64_t xNumel = 0;
        auto ret = ValidateX(xDtype, xNumel);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "tiling validate failed"), return ret);
        ret = ValidateClampScalars(xDtype);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "tiling validate failed"), return ret);
        bool maskBool = false;
        ret = ValidateOutputs(xDtype, xNumel, maskBool);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "tiling validate failed"), return ret);
        ret = ValidateAttrs();
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "tiling validate failed"), return ret);

        const bool isFp16 = (xDtype == ge::DT_FLOAT16);
        totalElements_ = static_cast<uint64_t>(xNumel);

        // ---- workspace slot 声明（即使为 0 也必须声明，否则运行时不绑定 workspace 指针）----
        size_t* currentWorkspace = ctx_->GetWorkspaceSizes(WORKSPACE_NUM);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, currentWorkspace);
        currentWorkspace[0] = WS_SYS_SIZE;

        // ---- 空 Tensor 短路（tileCount=0、usedCore=1；kernel 入口 totalElements==0 结构短路）----
        if (totalElements_ == 0) {
            OP_CHECK_IF(FillTilingData(TilePlan{0, 0, 0, 0, 0, 1}) != ge::GRAPH_SUCCESS,
                        OP_LOGE(ctx_, "fill tiling data failed"), return ge::GRAPH_FAILED);
            ctx_->SetBlockDim(1);
            OP_LOGI(ctx_->GetNodeName(), "ActsULQ tiling: empty tensor short-circuit (totalElements=0).");
            return ge::GRAPH_SUCCESS;
        }

        // ---- UB/多核切分 + 填 TilingData + SetBlockDim（tilingKey 已在入口置 0：REGISTER_NONE_TILING）----
        const uint32_t bpe = BytesPerElement(isFp16, maskBool);
        const uint64_t minUbSize = UB_RESERVED_BYTES + static_cast<uint64_t>(ALIGN_ELEM) * bpe;
        OP_CHECK_IF(ubSize_ < minUbSize,
                    OP_LOGE(ctx_, "ubSize is too small for one aligned tile: %llu < %llu",
                            static_cast<unsigned long long>(ubSize_), static_cast<unsigned long long>(minUbSize)),
                    return ge::GRAPH_FAILED);
        const TilePlan plan = ComputeTiles(ubSize_, coreNum_, totalElements_, isFp16, maskBool);
        OP_CHECK_IF(FillTilingData(plan) != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "fill tiling data failed"),
                    return ge::GRAPH_FAILED);
        ctx_->SetBlockDim(static_cast<uint32_t>(plan.usedCore));

        OP_LOGI(ctx_->GetNodeName(),
                "ActsULQ tiling: totalElements=%llu tileLength=%llu tileCount=%llu usedCore=%llu bpe=%u",
                static_cast<unsigned long long>(totalElements_), static_cast<unsigned long long>(plan.tileLength),
                static_cast<unsigned long long>(plan.tileCount), static_cast<unsigned long long>(plan.usedCore),
                BytesPerElement(isFp16, maskBool));
        return ge::GRAPH_SUCCESS;
    }

private:
    // 切分结果（纯数据，两路径共用）
    struct TilePlan {
        uint64_t tileLength;
        uint64_t tileTail;
        uint64_t tileCount;
        uint64_t tilesPerCore;
        uint64_t coresTail;
        uint64_t usedCore;
    };

    // ---- 段1：x 校验（dtype 白名单{FP16,FP32} + 元素总数取数与域校验）----
    // （框架 GetShapeSize：任一维为 0 早退 0/负维符号传播/溢出 INT64_MIN 哨兵；numel<0 统一拒
    // ——动态占位维/未知 rank/溢出同拒；==0 走 DoTiling 空 Tensor 短路）
    ge::graphStatus ValidateX(ge::DataType& xDtype, int64_t& xNumel)
    {
        const auto* xDesc = ctx_->GetInputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, xDesc);
        xDtype = xDesc->GetDataType();
        OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ctx_->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(),
                                                          "only FLOAT16 and FLOAT are supported"),
                    return ge::GRAPH_FAILED);

        const auto* shapeStorage = ctx_->GetInputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shapeStorage);
        const gert::Shape& shape = shapeStorage->GetStorageShape(); // 合轴取 storage（ND 下即原始 shape）
        xNumel = shape.GetShapeSize();
        OP_CHECK_IF(xNumel < 0,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(ctx_->GetNodeName(), "x", std::to_string(xNumel).c_str(),
                                                              "element count of x must not be negative"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    // ---- 段2：clamp 标量校验闭环（dtype==x 一致性 + numel==1；动态占位维 numel 为负≠1，与静态非标量/空同拒）----
    ge::graphStatus ValidateClampScalars(ge::DataType xDtype)
    {
        const char* clampNames[2] = {"clamp_min", "clamp_max"};
        for (int64_t i = 1; i <= 2; i++) {
            const auto* clampDesc = ctx_->GetInputDesc(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, clampDesc);
            const ge::DataType clampDtype = clampDesc->GetDataType();
            OP_CHECK_IF(clampDtype != xDtype,
                        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                            ctx_->GetNodeName(), (std::string(clampNames[i - 1]) + " and x").c_str(),
                            (Ops::Base::ToString(clampDtype) + " and " + Ops::Base::ToString(xDtype)).c_str(),
                            ("dtype(" + std::string(clampNames[i - 1]) + ") must equal dtype(x)").c_str()),
                        return ge::GRAPH_FAILED);
        }

        for (int64_t i = 1; i <= 2; i++) {
            const auto* clampStorage = ctx_->GetInputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, clampStorage);
            const gert::Shape& clampShape = clampStorage->GetStorageShape();
            OP_CHECK_IF(clampShape.GetShapeSize() != 1,
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(ctx_->GetNodeName(), clampNames[i - 1],
                                                                  std::to_string(clampShape.GetShapeSize()).c_str(),
                                                                  "must be scalar with size 1"),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    // ---- 段3：输出 dtype 防御性校验（mask 边 dtype 决定 UB 份额选择，越域拒绝）
    // + 输出 numel==x numel（输出 shape 恒等推导由 infershape 承载，此处为 tiling 层防御：
    // 输出 numel 为负（动态占位/未知 rank）或与 x numel 不等（双向）均拒）----
    // y/x_clamped_loss 恒 x.dtype；mask ∈ {x.dtype, DT_BOOL} 且两 mask 一致
    ge::graphStatus ValidateOutputs(ge::DataType xDtype, int64_t xNumel, bool& maskBool)
    {
        const auto* yDesc = ctx_->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, yDesc);
        OP_CHECK_IF(yDesc->GetDataType() != xDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        ctx_->GetNodeName(), "y and x",
                        (Ops::Base::ToString(yDesc->GetDataType()) + " and " + Ops::Base::ToString(xDtype)).c_str(),
                        "output y dtype must match x dtype"),
                    return ge::GRAPH_FAILED);
        const auto* maskMinDesc = ctx_->GetOutputDesc(1);
        const auto* maskMaxDesc = ctx_->GetOutputDesc(2);
        const auto* lossDesc = ctx_->GetOutputDesc(3);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, maskMinDesc);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, maskMaxDesc);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, lossDesc);
        OP_CHECK_IF(lossDesc->GetDataType() != xDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        ctx_->GetNodeName(), "x_clamped_loss and x",
                        (Ops::Base::ToString(lossDesc->GetDataType()) + " and " + Ops::Base::ToString(xDtype)).c_str(),
                        "output x_clamped_loss dtype must match x dtype"),
                    return ge::GRAPH_FAILED);
        // mask 边 dtype 已由 graph InferDataType 具体化（未声明→x.dtype），tiling 不做默认补齐；
        // 异常 UNDEFINED 走下方一致性/域校验拒绝
        ge::DataType maskMinDtype = maskMinDesc->GetDataType();
        ge::DataType maskMaxDtype = maskMaxDesc->GetDataType();
        OP_CHECK_IF(maskMinDtype != maskMaxDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        ctx_->GetNodeName(), "clamp_min_mask and clamp_max_mask",
                        (Ops::Base::ToString(maskMinDtype) + " and " + Ops::Base::ToString(maskMaxDtype)).c_str(),
                        "mask outputs dtype must be consistent"),
                    return ge::GRAPH_FAILED);
        // tiling 只区分「BOOL/浮点」两种 UB 份额（IO dtype 组合的合法性由注册面约束）；
        // 这里仅防御 UB 份额越域值（如 INT32），不强制浮点 mask 与 x 同宽。
        const bool maskIsFloat = (maskMinDtype == ge::DT_FLOAT || maskMinDtype == ge::DT_FLOAT16);
        OP_CHECK_IF(maskMinDtype != ge::DT_BOOL && !maskIsFloat,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ctx_->GetNodeName(), "clamp_min_mask",
                                                          Ops::Base::ToString(maskMinDtype).c_str(),
                                                          "mask output dtype must be a float dtype or DT_BOOL"),
                    return ge::GRAPH_FAILED);
        maskBool = (maskMinDtype == ge::DT_BOOL);

        const char* outputNames[4] = {"y", "clamp_min_mask", "clamp_max_mask", "x_clamped_loss"};
        for (int64_t i = 0; i < 4; i++) {
            const auto* outStorage = ctx_->GetOutputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, outStorage);
            const gert::Shape& outShape = outStorage->GetStorageShape();
            const int64_t outNumel = outShape.GetShapeSize();
            OP_CHECK_IF(outNumel != xNumel,
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(ctx_->GetNodeName(), outputNames[i],
                                                                  std::to_string(outNumel).c_str(),
                                                                  "output element count must equal element count of x"),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    // ---- attr 校验（num_bits 值域 + fixed_min 下沉）----
    ge::graphStatus ValidateAttrs()
    {
        const auto* attrs = ctx_->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, attrs);
        const auto* fixedMinAttr = attrs->GetAttrPointer<bool>(0);
        const auto* numBitsAttr = attrs->GetAttrPointer<int64_t>(1);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, fixedMinAttr);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, numBitsAttr);
        OP_CHECK_IF(
            *numBitsAttr != 8,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_->GetNodeName(), "num_bits", std::to_string(*numBitsAttr).c_str(),
                                                  "num_bits only supports 8"),
            return ge::GRAPH_FAILED);
        fixedMin_ = (*fixedMinAttr) ? 1U : 0U;
        return ge::GRAPH_SUCCESS;
    }

    // ---- 纯切分计算（bpe→ubTileCap→tileLength→tileCount/tail→多核均摊）----
    static TilePlan ComputeTiles(uint64_t ubSize, int64_t coreNum, uint64_t totalElements, bool isFp16, bool maskBool)
    {
        const uint32_t bpe = BytesPerElement(isFp16, maskBool);
        const uint64_t ubTileCap = (ubSize - UB_RESERVED_BYTES) / bpe;
        uint64_t tileLength = std::min<uint64_t>(ubTileCap, totalElements) / ALIGN_ELEM * ALIGN_ELEM;
        if (tileLength == 0) {
            tileLength = std::min<uint64_t>(ubTileCap, static_cast<uint64_t>(ALIGN_ELEM)); // 退化保护
        }
        const uint64_t tileCount = (totalElements + tileLength - 1) / tileLength;
        const uint64_t tileTail = totalElements - (tileCount - 1) * tileLength;
        const uint64_t usedCore = std::max<uint64_t>(1, std::min<uint64_t>(coreNum, tileCount));
        const uint64_t tilesPerCore = tileCount / usedCore;
        const uint64_t coresTail = tileCount % usedCore;
        return TilePlan{tileLength, tileTail, tileCount, tilesPerCore, coresTail, usedCore};
    }

    // ---- 填 TilingData（基础字段 + 切分字段，两路径共用）----
    ge::graphStatus FillTilingData(const TilePlan& plan)
    {
        auto* td = ctx_->GetTilingData<ActsULQTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, td);
        td->totalElements = static_cast<uint32_t>(totalElements_);
        td->fixedMin = fixedMin_;
        td->numBits = 8U;
        td->tileLength = static_cast<uint32_t>(plan.tileLength);
        td->tileTail = static_cast<uint32_t>(plan.tileTail);
        td->tileCount = static_cast<uint32_t>(plan.tileCount);
        td->tilesPerCore = static_cast<uint32_t>(plan.tilesPerCore);
        td->coresTail = static_cast<uint32_t>(plan.coresTail);
        td->usedCoreNum = static_cast<uint32_t>(plan.usedCore);
        return ge::GRAPH_SUCCESS;
    }

private:
    gert::TilingContext* ctx_ = nullptr;
    int64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t totalElements_ = 0;
    uint32_t fixedMin_ = 0;
};

static ge::graphStatus ActsULQTilingParse([[maybe_unused]] gert::TilingParseContext* context)
{
    // 编译信息占位（模板契约：必须定义，入图场景依赖）；实际平台查询在 TilingFunc 内进行
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ActsULQTilingFunc(gert::TilingContext* context)
{
    // nullptr 守卫
    if (context == nullptr) {
        OP_LOGE("ActsULQ", "tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(0);
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ActsULQTiling tiling(context, ubSize, coreNum);
    return tiling.DoTiling();
}

IMPL_OP_OPTILING(ActsULQ).Tiling(ActsULQTilingFunc).TilingParse<ActsULQCompileInfo>(ActsULQTilingParse);

} // namespace optiling
