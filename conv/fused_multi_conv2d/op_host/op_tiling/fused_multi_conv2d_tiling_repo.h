/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_TILING_REPO_H
#define FUSED_MULTI_CONV2D_TILING_REPO_H

#include <cstdint>
#include <memory>
#include <string>

#include "conv/common/op_host/conv_npu_arch_resolver.h"
#include "op_common/log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "register/tuning_bank_key_registry.h"
#include "register/tuning_tiling_registry.h"

#include "runtime_kb_api.h"

#include "../fused_multi_conv2d_tiling.h"
#include "../../op_kernel/arch35/fused_multi_conv2d_geometry.h"
#include "../../op_kernel/fused_multi_conv2d_tiling_key.h"

/*!
 * \file fused_multi_conv2d_tiling_repo.h
 * \brief fused_multi_conv2d 知识库(runtime_kb)接入:与 conv2d_v2 的 tuning repo 同构。
 *
 * 机制:
 *   - 匹配键 FusedMultiConv2dInputArgs 按 #pragma pack(1) 内存布局做 CommonHash,
 *     与条目 "info_dict" 反序列化后的 hash 比对,命中后 knowledge 直接回填 tiling 字段;
 *   - 条目文件:{TUNE_BANK_PATH}/{arch}/unified_bank/{arch}_{aic}_AiCore_FusedMultiConv2d_runtime_kb.json,
 *     每行一条 {"id","info_dict","knowledge","op","version"},knowledge 为全部 tiling 字段 + blockDim;
 *   - tiling 首次查询前会打印 "kb-match ... info_dict={...}",单行 JSON 可直接复制作为新条目的
 *     info_dict,便于替换/调优知识库后复测;
 *   - 命中即跳过在线分块搜索直接下发,条目非法(与当前输入不一致/超容量)则回退在线路径。
 */

namespace tuningtiling {

// 匹配键:字段顺序即 pack(1) 内存布局,布局决定 hash,不得调整。
#pragma pack(push, 1)
struct FusedMultiConv2dInputArgs {
    ge::DataType xDtype;
    ge::DataType fDtype;
    ge::DataType yDtype;
    int64_t xN;
    int64_t xC;
    int64_t xH;
    int64_t xW;
    int64_t cout1;
    int64_t cout2;
    int64_t kh1;
    int64_t kw1;
    int64_t kh2;
    int64_t kw2;
    int64_t strideH1;
    int64_t strideW1;
    int64_t strideH2;
    int64_t strideW2;
    int64_t padTop1;
    int64_t padBottom1;
    int64_t padLeft1;
    int64_t padRight1;
    int64_t padTop2;
    int64_t padBottom2;
    int64_t padLeft2;
    int64_t padRight2;
    int64_t groups1;
    int64_t groups2;
    bool biasFlag1;
    bool biasFlag2;
    bool reluFlag1;
    bool reluFlag2;
};
#pragma pack(pop)

// 知识库 tiling 字段集 = 全部 tiling 字段 + blockDim,与生成端(条目 JSON)字段名一致。
BEGIN_TUNING_TILING_DEF(FusedMultiConv2dTunnerTiling)
#define FC2D_REPO_KB_FIELD_DEF(member, name) TUNING_TILING_DATA_FIELD_DEF(uint64_t, name);
FC2D_FLAT_FIELDS(FC2D_REPO_KB_FIELD_DEF)
#undef FC2D_REPO_KB_FIELD_DEF
TUNING_TILING_DATA_FIELD_DEF(uint64_t, blockDim);
END_TUNING_TILING_DEF

#define FC2D_REPO_KB_FIELD_SCHEMA(member, name) FIELD(FusedMultiConv2dTunnerTiling, name),
DECLARE_SCHEMA(FusedMultiConv2dTunnerTiling,
               FC2D_FLAT_FIELDS(FC2D_REPO_KB_FIELD_SCHEMA) FIELD(FusedMultiConv2dTunnerTiling, blockDim));
#undef FC2D_REPO_KB_FIELD_SCHEMA

} // namespace tuningtiling

namespace FusedMultiConv2dRepo {

using FusedMultiConv2dShape::Align;
using FusedMultiConv2dShape::CeilDiv;
using FusedMultiConv2dShape::FlatGeom;
using FusedMultiConv2dShape::L0A_SLOT_BYTES;
using FusedMultiConv2dShape::MaxI;
using FusedMultiConv2dShape::MinI;
using FusedMultiConv2dShape::MMAD_M0;

constexpr int L0B_BYTES = 64 * 1024;
constexpr int L0C_ELEMS = 256 * 1024 / 4;
constexpr int L1_SEG_ALIGN = 512;
constexpr uint64_t KB_PROFILE_COUNT = FusedMultiConv2dTilingKey::PROFILE_COUNT;

// 知识库条目校验结果码(仅用于日志定位)。
enum KnowledgeStatus {
    KB_OK = 0,
    KB_SIGNATURE_MISMATCH,
    KB_DERIVED_SHAPE_MISMATCH,
    KB_FILTER_STORAGE_MISMATCH,
    KB_K_BLOCK_INVALID,
    KB_TASK_SPLIT_INVALID,
    KB_L0A_OVERFLOW,
    KB_L0B_OVERFLOW,
    KB_L0C_OVERFLOW,
    KB_MID_BUFFER_INVALID,
};

inline const char* KnowledgeStatusText(int status)
{
    switch (status) {
        case KB_OK:
            return "ok";
        case KB_SIGNATURE_MISMATCH:
            return "input signature differs from the knowledge entry";
        case KB_DERIVED_SHAPE_MISMATCH:
            return "derived conv shapes differ from the knowledge entry";
        case KB_FILTER_STORAGE_MISMATCH:
            return "filter storage shape differs from the knowledge entry";
        case KB_K_BLOCK_INVALID:
            return "K tile/segment fields are inconsistent";
        case KB_TASK_SPLIT_INVALID:
            return "band/segment/task fields are inconsistent";
        case KB_L0A_OVERFLOW:
            return "M tile exceeds L0A capacity";
        case KB_L0B_OVERFLOW:
            return "weight segment exceeds L0B capacity";
        case KB_L0C_OVERFLOW:
            return "accumulator exceeds L0C capacity";
        case KB_MID_BUFFER_INVALID:
            return "mid buffer count is invalid";
        default:
            return "unknown";
    }
}

// 当前 case 的签名:既用于构造匹配键,也用于校验条目是否与本输入一致。
struct CaseSignature {
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType fDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT16;
    int batch = 0;
    int cin = 0;
    int hin = 0;
    int win = 0;
    int cout1 = 0;
    int cout2 = 0;
    int kh1 = 0;
    int kw1 = 0;
    int kh2 = 0;
    int kw2 = 0;
    int stride1 = 0;
    int stride2 = 0;
    int padH1 = 0;
    int padW1 = 0;
    int padH2 = 0;
    int padW2 = 0;
    bool biasFlag1 = false;
    bool biasFlag2 = false;
    bool reluFlag1 = false;
    bool reluFlag2 = false;
    int elemBytes = 0;
    int weightElemBytes = 0;
    int midElemBytes = 0;
    int filterStorageK1 = 0; // FRACTAL_Z 外层 K 维期望值
    int filterStorageN1 = 0;
    int filterStorageK2 = 0;
    int filterStorageN2 = 0;
    const gert::StorageShape* f1Shape = nullptr; // 为空时跳过存储形状校验
    const gert::StorageShape* f2Shape = nullptr;
};

// 构造匹配键;signature 为当前 case 签名。
inline tuningtiling::FusedMultiConv2dInputArgs MakeInputArgs(const CaseSignature& signature)
{
    tuningtiling::FusedMultiConv2dInputArgs args{};
    args.xDtype = signature.xDtype;
    args.fDtype = signature.fDtype;
    args.yDtype = signature.yDtype;
    args.xN = signature.batch;
    args.xC = signature.cin;
    args.xH = signature.hin;
    args.xW = signature.win;
    args.cout1 = signature.cout1;
    args.cout2 = signature.cout2;
    args.kh1 = signature.kh1;
    args.kw1 = signature.kw1;
    args.kh2 = signature.kh2;
    args.kw2 = signature.kw2;
    args.strideH1 = signature.stride1;
    args.strideW1 = signature.stride1;
    args.strideH2 = signature.stride2;
    args.strideW2 = signature.stride2;
    args.padTop1 = signature.padH1;
    args.padBottom1 = signature.padH1;
    args.padLeft1 = signature.padW1;
    args.padRight1 = signature.padW1;
    args.padTop2 = signature.padH2;
    args.padBottom2 = signature.padH2;
    args.padLeft2 = signature.padW2;
    args.padRight2 = signature.padW2;
    args.groups1 = 1;
    args.groups2 = 1;
    args.biasFlag1 = signature.biasFlag1;
    args.biasFlag2 = signature.biasFlag2;
    args.reluFlag1 = signature.reluFlag1;
    args.reluFlag2 = signature.reluFlag2;
    return args;
}

// 打印匹配参数(每次 tiling 必打):info_dict 为单行紧凑 JSON,可直接复制为新条目的匹配键,
// 方便替换知识库后复测;npuArchKey 为空表示平台信息不可用(仅打印不查询)。
inline void LogKbMatch(gert::TilingContext* context, const CaseSignature& signature, const std::string& socVersion,
                       uint32_t aicNum)
{
    const tuningtiling::FusedMultiConv2dInputArgs args = MakeInputArgs(signature);
    try {
        const nlohmann::json infoDict = {
            {"xDtype", static_cast<int>(args.xDtype)},
            {"fDtype", static_cast<int>(args.fDtype)},
            {"yDtype", static_cast<int>(args.yDtype)},
            {"xN", args.xN},
            {"xC", args.xC},
            {"xH", args.xH},
            {"xW", args.xW},
            {"cout1", args.cout1},
            {"cout2", args.cout2},
            {"kh1", args.kh1},
            {"kw1", args.kw1},
            {"kh2", args.kh2},
            {"kw2", args.kw2},
            {"strideH1", args.strideH1},
            {"strideW1", args.strideW1},
            {"strideH2", args.strideH2},
            {"strideW2", args.strideW2},
            {"padTop1", args.padTop1},
            {"padBottom1", args.padBottom1},
            {"padLeft1", args.padLeft1},
            {"padRight1", args.padRight1},
            {"padTop2", args.padTop2},
            {"padBottom2", args.padBottom2},
            {"padLeft2", args.padLeft2},
            {"padRight2", args.padRight2},
            {"groups1", args.groups1},
            {"groups2", args.groups2},
            {"biasFlag1", args.biasFlag1},
            {"biasFlag2", args.biasFlag2},
            {"reluFlag1", args.reluFlag1},
            {"reluFlag2", args.reluFlag2},
        };
        OP_LOGI(context->GetNodeName(), "fused_multi_conv2d kb-match: soc=%s aic=%u bank=%s info_dict=%s",
                socVersion.c_str(), aicNum, socVersion.empty() ? "disabled" : "enabled", infoDict.dump().c_str());
    } catch (const std::exception& exc) {
        OP_LOGW(context->GetNodeName(), "fused_multi_conv2d kb-match: serialize info_dict failed: %s", exc.what());
    }
}

// 校验条目与当前输入一致:签名 → 推导尺寸 → 权重存储形状 → K 分块 → 任务划分 → L0 容量。
inline int ValidateKnowledge(const CaseSignature& signature, const FlatGeom& flat, int blockDim, uint32_t aicNum)
{
    if (flat.batch != signature.batch || flat.cin != signature.cin || flat.hin != signature.hin ||
        flat.win != signature.win || flat.cout1 != signature.cout1 || flat.cout2 != signature.cout2 ||
        flat.kh1 != signature.kh1 || flat.kw1 != signature.kw1 || flat.kh2 != signature.kh2 ||
        flat.kw2 != signature.kw2 || flat.stride1 != signature.stride1 || flat.stride2 != signature.stride2 ||
        flat.padH1 != signature.padH1 || flat.padW1 != signature.padW1 || flat.padH2 != signature.padH2 ||
        flat.padW2 != signature.padW2 || flat.elemBytes != signature.elemBytes ||
        flat.weightElemBytes != signature.weightElemBytes || flat.midElemBytes != signature.midElemBytes) {
        return KB_SIGNATURE_MISMATCH;
    }
    const int64_t ho1 = (signature.hin + 2 * signature.padH1 - signature.kh1) / signature.stride1 + 1;
    const int64_t wo1 = (signature.win + 2 * signature.padW1 - signature.kw1) / signature.stride1 + 1;
    const int64_t ho2 = (ho1 + 2 * signature.padH2 - signature.kh2) / signature.stride2 + 1;
    const int64_t wo2 = (wo1 + 2 * signature.padW2 - signature.kw2) / signature.stride2 + 1;
    if (flat.ho1 != ho1 || flat.wo1 != wo1 || flat.ho2 != ho2 || flat.wo2 != wo2 ||
        flat.k1 != signature.cin * signature.kh1 * signature.kw1 ||
        flat.k2 != signature.cout1 * signature.kh2 * signature.kw2) {
        return KB_DERIVED_SHAPE_MISMATCH;
    }
    const int32_t weightC0 = 32 / signature.weightElemBytes;
    if (signature.f1Shape != nullptr && (signature.f1Shape->GetStorageShape().GetDimNum() != 4 ||
                                         signature.f1Shape->GetStorageShape().GetDim(0) != signature.filterStorageK1 ||
                                         signature.f1Shape->GetStorageShape().GetDim(1) != signature.filterStorageN1 ||
                                         signature.f1Shape->GetStorageShape().GetDim(2) != 16 ||
                                         signature.f1Shape->GetStorageShape().GetDim(3) != weightC0)) {
        return KB_FILTER_STORAGE_MISMATCH;
    }
    if (signature.f2Shape != nullptr && (signature.f2Shape->GetStorageShape().GetDimNum() != 4 ||
                                         signature.f2Shape->GetStorageShape().GetDim(0) != signature.filterStorageK2 ||
                                         signature.f2Shape->GetStorageShape().GetDim(1) != signature.filterStorageN2 ||
                                         signature.f2Shape->GetStorageShape().GetDim(2) != 16 ||
                                         signature.f2Shape->GetStorageShape().GetDim(3) != weightC0)) {
        return KB_FILTER_STORAGE_MISMATCH;
    }
    if (flat.tileK1 <= 0 || flat.tileK2 <= 0 || flat.mMax1 <= 0 || flat.mMax2 <= 0 ||
        static_cast<int64_t>(flat.l0bChunks1) * flat.l0bChunkK1 != flat.k1 ||
        static_cast<int64_t>(flat.l0bChunks2) * flat.l0bChunkK2 != flat.k2 || flat.k1 % flat.tileK1 != 0 ||
        flat.k2 % flat.tileK2 != 0 || flat.l0bChunkK1 % flat.tileK1 != 0 || flat.l0bChunkK2 % flat.tileK2 != 0 ||
        flat.tilesPerChunk1 != flat.l0bChunkK1 / flat.tileK1 || flat.tilesPerChunk2 != flat.l0bChunkK2 / flat.tileK2 ||
        (flat.l0bChunks1 != 1 && flat.l0bPP1 == 0) || (flat.l0bChunks2 != 1 && flat.l0bPP2 == 0) ||
        (flat.w1Stage != 0 && flat.w1Stage != 1) || (flat.w2Stage != 0 && flat.w2Stage != 1) ||
        (flat.fmBufferCount != 1 && flat.fmBufferCount != 2)) {
        return KB_K_BLOCK_INVALID;
    }
    if (flat.hb <= 0 || flat.ho2 % flat.hb != 0 || flat.nchunk != flat.ho2 / flat.hb || flat.nwseg <= 0 ||
        (long long)flat.wseg * flat.nwseg < flat.wo2 || flat.chunkTotal != flat.batch * flat.nchunk * flat.nwseg ||
        blockDim <= 0 || blockDim > static_cast<int>(aicNum) ||
        flat.chunksPerCore != CeilDiv(flat.chunkTotal, MinI(blockDim, flat.chunkTotal))) {
        return KB_TASK_SPLIT_INVALID;
    }
    const int64_t expectedMidRows = static_cast<int64_t>(flat.stride2) * (flat.hb - 1) + flat.kh2;
    if (flat.midRows != expectedMidRows) {
        return KB_DERIVED_SHAPE_MISMATCH;
    }
    const int64_t rawMidColE = static_cast<int64_t>(flat.wo2 - 1) * flat.stride2 - flat.padW2 + flat.kw2;
    const int64_t wSub = (flat.wo1 < rawMidColE) ? flat.wo1 : rawMidColE;
    constexpr int64_t maxFlatField = 2147483647LL;
    if (wSub <= 0 || static_cast<int64_t>(flat.midRows) * wSub > maxFlatField ||
        static_cast<int64_t>(flat.stride2) * flat.hb * wSub > maxFlatField) {
        return KB_DERIVED_SHAPE_MISMATCH;
    }
    if (flat.midBufferCount < 1) {
        return KB_MID_BUFFER_INVALID;
    }
    if (flat.midBufferCount >= 2) {
        // overlap/REUSE 路径要求整宽；midBufferCount>=3 仅由在线 growMidRing 在 Kh2>stride2 时撑出，
        // 上限与在线一致：min(max(8, totalTasks), min(chunksPerCore, heightBandCount))，且至少 2 槽。
        if (flat.nwseg != 1) {
            return KB_MID_BUFFER_INVALID;
        }
        if (flat.midBufferCount > 2) {
            if (flat.kh2 <= flat.stride2) {
                return KB_MID_BUFFER_INVALID;
            }
            const int chain = MinI(flat.chunksPerCore, MaxI(flat.nchunk, 1));
            const int maxSlots = MaxI(2, MinI(MaxI(8, flat.chunkTotal), chain));
            if (flat.midBufferCount > maxSlots) {
                return KB_MID_BUFFER_INVALID;
            }
        }
    }
    if (flat.fmAddr < 0 || flat.midAddr < 0 || flat.w1Addr < 0 || flat.w2Addr < 0 || flat.b1Addr < 0 ||
        flat.fmElems <= 0 || flat.midElems <= 0 || flat.w1Elems <= 0 || flat.w2Elems <= 0) {
        return KB_K_BLOCK_INVALID;
    }
    const int64_t fmEnd = static_cast<int64_t>(flat.fmAddr) +
                          static_cast<int64_t>(flat.fmElems) * flat.elemBytes * flat.fmBufferCount;
    const int64_t midEnd = static_cast<int64_t>(flat.midAddr) +
                           static_cast<int64_t>(flat.midElems) * flat.midBufferCount * flat.midElemBytes;
    const int64_t w1End = static_cast<int64_t>(flat.w1Addr) + static_cast<int64_t>(flat.w1Elems) * flat.weightElemBytes;
    const int64_t w2End = static_cast<int64_t>(flat.w2Addr) + static_cast<int64_t>(flat.w2Elems) * flat.weightElemBytes;
    if (fmEnd > flat.midAddr || midEnd > flat.w1Addr) {
        return KB_MID_BUFFER_INVALID;
    }
    if (w1End > flat.w2Addr || w2End > flat.b1Addr) {
        return KB_K_BLOCK_INVALID;
    }
    const int32_t cout1A = Align(flat.cout1, MMAD_M0);
    const int32_t cout2A = Align(flat.cout2, MMAD_M0);
    const int64_t l0a1 = static_cast<int64_t>(Align(flat.mMax1, MMAD_M0)) * flat.tileK1 * flat.elemBytes;
    const int64_t l0a2 = static_cast<int64_t>(Align(flat.mMax2, MMAD_M0)) * flat.tileK2 * flat.midElemBytes;
    if (l0a1 > L0A_SLOT_BYTES || l0a2 > L0A_SLOT_BYTES) {
        return KB_L0A_OVERFLOW;
    }
    const int64_t l0b1 = static_cast<int64_t>(cout1A) * flat.l0bChunkK1 * flat.weightElemBytes *
                         (flat.l0bPP1 != 0 ? 2 : 1);
    const int64_t l0b2 = static_cast<int64_t>(cout2A) * flat.l0bChunkK2 * flat.weightElemBytes *
                         (flat.l0bPP2 != 0 ? 2 : 1);
    if (l0b1 > L0B_BYTES || l0b2 > L0B_BYTES) {
        return KB_L0B_OVERFLOW;
    }
    if (flat.l0bChunks1 == 1 && flat.l0bChunks2 == 1) {
        const int64_t w1FullElems = static_cast<int64_t>(cout1A) * flat.k1;
        const int64_t w2FullElems = static_cast<int64_t>(cout2A) * flat.k2;
        const int64_t w1FullBytes = w1FullElems * flat.weightElemBytes;
        const int64_t w2FullBytes = w2FullElems * flat.weightElemBytes;
        if (flat.l0bPP1 != 0 || flat.l0bPP2 != 0 || flat.w1Stage != 0 || flat.w2Stage != 0 ||
            flat.w1Elems != w1FullElems || flat.w2Elems != w2FullElems || flat.l0bElems != w1FullElems + w2FullElems) {
            return KB_K_BLOCK_INVALID;
        }
        if (w1FullBytes + w2FullBytes > L0B_BYTES) {
            return KB_L0B_OVERFLOW;
        }
    }
    const int64_t l0c1 = static_cast<int64_t>(Align(flat.mMax1, MMAD_M0)) * cout1A;
    const int64_t l0c2 = static_cast<int64_t>(Align(flat.mMax2, MMAD_M0)) * cout2A;
    // 槽跨度按 ConfigureAccumulatorBuffers 的两种布局分别校验：
    // 共享槽（两层同槽跨 max(l0c1, l0c2)）或独立槽（各层 stride 为 0 或等于自身 l0cN）。
    const int64_t sharedStride = l0c1 > l0c2 ? l0c1 : l0c2;
    const bool sharedSlots = flat.l0cStride != 0 && flat.l0cStride == flat.l0cStride2;
    const bool strideValid = sharedSlots ? (flat.l0cStride == sharedStride) :
                                           ((flat.l0cStride == 0 || flat.l0cStride == l0c1) &&
                                            (flat.l0cStride2 == 0 || flat.l0cStride2 == l0c2));
    if (l0c1 > L0C_ELEMS || l0c2 > L0C_ELEMS || !strideValid || flat.l0cElems > L0C_ELEMS ||
        flat.l0cElems < flat.l0cStride + l0c1 || flat.l0cElems < flat.l0cStride2 + l0c2) {
        return KB_L0C_OVERFLOW;
    }
    // midBufferCount=2 的 overlap 模板自带 band 间事件同步，不要求 shared L0C 槽。
    return KB_OK;
}

// 查询知识库并回填 tiling 字段;socVersion/aicNum 为当前平台,
// flat/blockDim 接收结果。命中且校验通过返回 true;未命中或条目非法返回 false(走在线路径)。
inline bool TryGetTiling(gert::TilingContext* context, const CaseSignature& signature, const std::string& socVersion,
                         uint32_t aicNum, FlatGeom& flat, int& blockDim)
{
    if (socVersion.empty()) {
        return false;
    }
    const tuningtiling::FusedMultiConv2dInputArgs args = MakeInputArgs(signature);
    tuningtiling::TuningTilingDefPtr tilingDef;
    const uint32_t ret = Ops::NN::QueryBank(&args, sizeof(args), "FusedMultiConv2d", socVersion, aicNum, tilingDef);
    if (ret != 0 || tilingDef == nullptr) {
        return false;
    }
    auto repoTiling = std::static_pointer_cast<tuningtiling::FusedMultiConv2dTunnerTiling>(tilingDef);
    if (repoTiling == nullptr) {
        return false;
    }
#define FC2D_REPO_KB_LOAD(member, name) flat.member = static_cast<int>(repoTiling->name);
    FC2D_FLAT_FIELDS(FC2D_REPO_KB_LOAD)
#undef FC2D_REPO_KB_LOAD
    blockDim = static_cast<int>(repoTiling->blockDim);
    // 派生量不入知识库条目（旧条目缺字段读零），按在线 Flatten 同一公式补算，
    // 保证 KB 命中与在线路径下发的 tiling 完全一致。
    flat.alignedCout1 = Align(flat.cout1, MMAD_M0);
    flat.alignedCout2 = Align(flat.cout2, MMAD_M0);
    // 双缓冲字段：旧条目缺字段时读到的不是零而是分配器残留（ASAN 下为 0xBE 填充），
    // 故按"非法值即缺省"处理，仅 1/2 视为有效。
    if (flat.fmBufferCount != 1 && flat.fmBufferCount != 2) {
        flat.fmBufferCount = 1;
    }
    // midBufferCount 支持 online overlap/REUSE 的 >=2 槽；旧条目缺字段（0）按 1 兼容。
    if (flat.midBufferCount == 0) {
        flat.midBufferCount = 1;
    }
    flat.w1SegElems = flat.l0bChunkK1 * flat.alignedCout1;
    flat.w2SegElems = flat.l0bChunkK2 * flat.alignedCout2;
    const FusedMultiConv2dShape::TileSpec secondRunTiles = FusedMultiConv2dShape::MakeTileSpec(flat.hb * flat.wo2,
                                                                                               flat.mMax2, 1);
    flat.conv2TileN = secondRunTiles.n;
    flat.conv2TileBase = secondRunTiles.base;
    flat.conv2TileExtra = secondRunTiles.extra;
    flat.rowsPerRun = flat.hb;
    flat.mRun = flat.hb * flat.wo2;
    flat.nRun = 1;
    const int status = ValidateKnowledge(signature, flat, blockDim, aicNum);
    if (status != KB_OK) {
        OP_LOGW(context->GetNodeName(),
                "fused_multi_conv2d kb-hit but rejected: blockDim=%d reason=%s; fix or remove the knowledge entry",
                blockDim, KnowledgeStatusText(status));
        return false;
    }
    FusedMultiConv2dShape::ComputeConv1TileFields(flat);
    return true;
}

// 直接下发知识库条目(与在线路径的序列化完全一致,仅日志多一个 kb 来源标记)。
inline ge::graphStatus SaveFlatTilingData(gert::TilingContext* context, const FlatGeom& flat, uint32_t blockDim,
                                          uint32_t aicNum, uint32_t fixedShift1, uint32_t fixedShift2,
                                          uint32_t hasBias1, uint32_t hasBias2, uint32_t relu1, uint32_t relu2,
                                          int32_t offsetX1, int32_t offsetX2, int32_t attrStride1 = 0,
                                          int32_t attrStride2 = 0)
{
    const uint64_t tilingKey = FusedMultiConv2dTilingKey::SelectKey(flat);
    optiling::FusedMultiConv2dTilingData tilingData;
#define FC2D_REPO_SET_FIELD(member, name) tilingData.set_##name(static_cast<uint32_t>(flat.member));
    FC2D_FLAT_FIELDS(FC2D_REPO_SET_FIELD)
#undef FC2D_REPO_SET_FIELD
    tilingData.set_blockDim(blockDim);
    tilingData.set_fixedShift1(fixedShift1);
    tilingData.set_fixedShift2(fixedShift2);
    tilingData.set_hasBias1(hasBias1);
    tilingData.set_hasBias2(hasBias2);
    tilingData.set_relu1(relu1);
    tilingData.set_relu2(relu2);
    // 运行期属性 offset_x 不参与选路/知识库签名，但必须随 tilingData 原样下发（否则 KB 命中时补边值丢失为 0）。
    tilingData.set_offsetX1(offsetX1);
    tilingData.set_offsetX2(offsetX2);
    OP_LOGI(context->GetNodeName(),
            "tiling[kb]: x=[%d,%d,%d,%d] "
            "conv1=[%d,%d,%d,%d](k=%dx%d,s=%d,p=%dx%d) "
            "conv2=[%d,%d,%d,%d](k=%dx%d,s=%d,p=%dx%d) | "
            "hb=%d nchunk=%d wseg=%d nwseg=%d chunkTotal=%d blockDim=%u/%u "
            "tileK=%d/%d maxM=%d/%d l0bSegments=%d/%d weightStage=%d/%d l0cStride=%d/%d "
            "foldStride=%d/%d tilingKey=%lu",
            flat.batch, flat.cin, flat.hin, flat.win, flat.batch, flat.cout1, flat.ho1, flat.wo1, flat.kh1, flat.kw1,
            (attrStride1 != 0 ? attrStride1 : flat.stride1), flat.padH1, flat.padW1, flat.batch, flat.cout2, flat.ho2,
            flat.wo2, flat.kh2, flat.kw2, (attrStride2 != 0 ? attrStride2 : flat.stride2), flat.padH2, flat.padW2,
            flat.hb, flat.nchunk, flat.wseg, flat.nwseg, flat.chunkTotal, blockDim, aicNum, flat.tileK1, flat.tileK2,
            flat.mMax1, flat.mMax2, flat.l0bChunks1, flat.l0bChunks2, flat.w1Stage, flat.w2Stage, flat.l0cStride,
            flat.l0cStride2, flat.stride1, flat.stride2, static_cast<unsigned long>(tilingKey));
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(16 * 1024 * 1024);
    return ge::GRAPH_SUCCESS;
}

} // namespace FusedMultiConv2dRepo

#endif
