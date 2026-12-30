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
 * \file softmax_v2_tiling.h
 * \brief
 */

#ifndef SOFTMAX_V2_TILING_BASE_H_
#define SOFTMAX_V2_TILING_BASE_H_
#include <algorithm>
#include <cmath>
#include <cstring>
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "register/op_impl_registry.h"
#include <string>
#include <vector>
#include <exe_graph/runtime/tiling_context.h>
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

namespace optiling {
using namespace Ops::NN::Optiling;
// ar小尾轴
BEGIN_TILING_DATA_DEF(SoftmaxV2ArSmallRTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);   // A轴大小
TILING_DATA_FIELD_DEF(int64_t, totalRLen);    // R轴大小
TILING_DATA_FIELD_DEF(int64_t, totalTiles);   // tiling块数量
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore); // 单核处理的tiling块数
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);    // tiling块在A方向的长度
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);   // tiling块在A方向的尾块长度
TILING_DATA_FIELD_DEF(int64_t, rTileBase);    // r基础块，用于TransDataTo5HD
TILING_DATA_FIELD_DEF(int64_t, rAligned);
END_TILING_DATA_DEF;

// Single-tile layouts derive their partition from the key and block
// index. Only the last tile and masked lanes need runtime dimensions.
BEGIN_TILING_DATA_DEF(SoftmaxV2FixedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, a);
TILING_DATA_FIELD_DEF(uint32_t, r);
END_TILING_DATA_DEF;

inline void SaveFixedTiling(gert::TilingContext* context, uint32_t rows, uint32_t width)
{
    SoftmaxV2FixedTilingData fixed;
    fixed.set_a(rows);
    fixed.set_r(width);
    auto raw = context->GetRawTilingData();
    fixed.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(fixed.GetDataSize());
}

// ar全载
BEGIN_TILING_DATA_DEF(SoftmaxV2ARTilingData)
TILING_DATA_FIELD_DEF(int64_t, a);             // x输入行数，A轴大小
TILING_DATA_FIELD_DEF(int64_t, r);             // x输入列数，R轴大小
TILING_DATA_FIELD_DEF(int64_t, rAligned);      // x输入列数，R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubFactor);      // UB内一次循环处理的a_in_in
TILING_DATA_FIELD_DEF(int64_t, aBlockFactor);  // 单核处理的行数a_in
TILING_DATA_FIELD_DEF(int64_t, rLoopCount);    // r / VL_Len
TILING_DATA_FIELD_DEF(int64_t, binaryTmpSize); // binaryTmpLocalTensor的字节大小
END_TILING_DATA_DEF;

// ar重计算
BEGIN_TILING_DATA_DEF(SoftmaxV2ArRecomputeTilingData)
TILING_DATA_FIELD_DEF(int64_t, a);              // x输入行数，A轴大小
TILING_DATA_FIELD_DEF(int64_t, r);              // x输入列数，R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubFactor);       // UB处理的r_in
TILING_DATA_FIELD_DEF(int64_t, ubFactorTail);   // UB处理的r_in的尾块，值可能为0
TILING_DATA_FIELD_DEF(int64_t, aBlockFactor);   // 每个AIV处理的行数a_in
TILING_DATA_FIELD_DEF(int64_t, aLoopCountCeil); // CeilDiv(r, r_in)
TILING_DATA_FIELD_DEF(int64_t, basicBlockLoop); // 二分累加：循环次数，折叠点左半部分的block数量
TILING_DATA_FIELD_DEF(int64_t, mainFoldCount); // 二分累加：折叠的块数，折叠点右半部分的block数量减1
END_TILING_DATA_DEF;

// ara 全载
BEGIN_TILING_DATA_DEF(SoftmaxV2ARATilingData)
TILING_DATA_FIELD_DEF(int64_t, totalA1Len);
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, a1Outer);
TILING_DATA_FIELD_DEF(int64_t, tileA1Len);
TILING_DATA_FIELD_DEF(int64_t, tileA1Tail);
TILING_DATA_FIELD_DEF(int64_t, a0Outer);
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);
// 二分累加
TILING_DATA_FIELD_DEF(uint16_t, binaryAddK);
TILING_DATA_FIELD_DEF(uint16_t, binaryAddLast);
TILING_DATA_FIELD_DEF(uint16_t, binaryAddInnerLoop);
TILING_DATA_FIELD_DEF(uint16_t, remainderLoopCount);
TILING_DATA_FIELD_DEF(uint16_t, quotientLoopCount);
TILING_DATA_FIELD_DEF(uint16_t, remainderTailCount);
TILING_DATA_FIELD_DEF(uint32_t, remainderOffset);
TILING_DATA_FIELD_DEF(uint32_t, baseLineOffset);
TILING_DATA_FIELD_DEF(uint32_t, validNumInXUb);
TILING_DATA_FIELD_DEF(uint32_t, quotientTailOffset);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset0);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset1);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset2);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset3);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset4);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset5);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset6);
TILING_DATA_FIELD_DEF(uint32_t, remainderTailOffset7);
END_TILING_DATA_DEF;

// ara重计算
BEGIN_TILING_DATA_DEF(SoftmaxV2ARARecomputeTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalRLen);
TILING_DATA_FIELD_DEF(int64_t, totalA0Len);
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, tilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, tileA0Outer);
TILING_DATA_FIELD_DEF(int64_t, tileA0Len);
TILING_DATA_FIELD_DEF(int64_t, tileA0Tail);
// 二分累加
TILING_DATA_FIELD_DEF(int64_t, binAddRFactor);
TILING_DATA_FIELD_DEF(int64_t, binAddRLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddRTotalLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddRTail);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCount);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheID);
END_TILING_DATA_DEF;

constexpr int32_t TEMPLATE_AR_SMALL_R_PRIORITY = 50;
constexpr int32_t TEMPLATE_AR_FULL_LOAD_PRIORITY = 100;
constexpr int32_t TEMPLATE_AR_RECOMPUTE_PRIORITY = 200;
constexpr int32_t TEMPLATE_ARA_FULL_LOAD_PRIORITY = 300;
constexpr int32_t TEMPLATE_ARA_RECOMPUTE_PRIORITY = 400;

constexpr int64_t TILINGKEY_AR_SMALL_R = 500;
constexpr int64_t TILINGKEY_AR = 1000;
constexpr int64_t TILINGKEY_FAST_AR = 1001;
constexpr int64_t TILINGKEY_FAST_128 = 1002;
constexpr int64_t TILINGKEY_FAST_256 = 1003;
constexpr int64_t TILINGKEY_FAST_512 = 1004;
constexpr int64_t TILINGKEY_FAST_32X8 = 1005;
constexpr int64_t TILINGKEY_FAST_32X16 = 1006;
constexpr int64_t TILINGKEY_FAST_64X8 = 1007;
constexpr int64_t TILINGKEY_FAST_256X4 = 1008;
constexpr int64_t TILINGKEY_FAST_512X4 = 1009;
constexpr int64_t TILINGKEY_FAST_1024X2 = 1010;
constexpr int64_t TILINGKEY_FAST_4096X1 = 1011;
constexpr int64_t TILINGKEY_FAST_TAIL = 1012;
constexpr int64_t TILINGKEY_FAST_STREAM_128 = 1013;
constexpr int64_t TILINGKEY_FAST_STREAM_256 = 1014;
constexpr int64_t TILINGKEY_FAST_128X40 = 1015;
constexpr int64_t TILINGKEY_FAST_NARROW = 1016;
constexpr int64_t TILINGKEY_FAST_STREAM_64 = 1017;
constexpr int64_t TILINGKEY_FAST_STREAM_512 = 1018;
constexpr int64_t TILINGKEY_FAST_STREAM_1024 = 1019;
constexpr int64_t TILINGKEY_FAST_TAIL_SINGLE = 1020;
constexpr int64_t TILINGKEY_FAST_64 = 1021;
constexpr int64_t TILINGKEY_FAST_PAD_128 = 1022;
constexpr int64_t TILINGKEY_FAST_PAD_192 = 1023;
constexpr int64_t TILINGKEY_FAST_PAD_256 = 1024;
constexpr int64_t TILINGKEY_FAST_TAIL_64 = 1025;
constexpr int64_t TILINGKEY_FAST_TAIL_128 = 1026;
constexpr int64_t TILINGKEY_FAST_TAIL_256 = 1027;
constexpr int64_t TILINGKEY_FAST_STREAM_WIDE = 1028;
constexpr int64_t TILINGKEY_FAST_PAD_512 = 1029;
constexpr int64_t TILINGKEY_FAST_PAD_768 = 1030;
constexpr int64_t TILINGKEY_FAST_PAD_1024 = 1031;
constexpr int64_t TILINGKEY_FAST_PAIRED_TAIL = 1032;
constexpr int64_t TILINGKEY_FAST_RESIDENT_256 = 1033;
constexpr int64_t TILINGKEY_FAST_64X16 = 1034;
constexpr int64_t TILINGKEY_FAST_128X64 = 1035;
constexpr int64_t TILINGKEY_FAST_TAIL_512 = 1036;
constexpr int64_t TILINGKEY_FAST_TAIL_768 = 1037;
constexpr int64_t TILINGKEY_FAST_TAIL_1024 = 1038;
constexpr int64_t TILINGKEY_AR_RECOMPUTE = 2000;
constexpr int64_t TILINGKEY_ARA = 10000;
constexpr int64_t TILINGKEY_FAST_ARA = 10001;
constexpr int64_t TILINGKEY_FAST_ARA_64X32 = 10002;
constexpr int64_t TILINGKEY_ARA_RECOMPUTE = 20000;

REGISTER_TILING_DATA_CLASS(SoftmaxV2_500, SoftmaxV2ArSmallRTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1000, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1001, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1002, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1003, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1004, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1005, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1006, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1007, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1008, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1009, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1010, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1011, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1012, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1013, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1014, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1015, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1016, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1017, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1018, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1019, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1020, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1021, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1022, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1023, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1024, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1025, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1026, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1027, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1028, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1029, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1030, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1031, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1032, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1033, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1034, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1035, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1036, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1037, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_1038, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_2000, SoftmaxV2ArRecomputeTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_10000, SoftmaxV2ARATilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_10001, SoftmaxV2ARATilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2_10002, SoftmaxV2FixedTilingData);
REGISTER_TILING_DATA_CLASS(SoftmaxV2, SoftmaxV2ARARecomputeTilingData);

// log_softmax_v2
REGISTER_TILING_DATA_CLASS(LogSoftmaxV2_500, SoftmaxV2ArSmallRTilingData);
REGISTER_TILING_DATA_CLASS(LogSoftmaxV2_1000, SoftmaxV2ARTilingData);
REGISTER_TILING_DATA_CLASS(LogSoftmaxV2_2000, SoftmaxV2ArRecomputeTilingData);
REGISTER_TILING_DATA_CLASS(LogSoftmaxV2_10000, SoftmaxV2ARATilingData);
REGISTER_TILING_DATA_CLASS(LogSoftmaxV2, SoftmaxV2ARARecomputeTilingData);

struct SoftmaxV2CompileInfo {
    int32_t coreNum;
    int64_t ubSize;
    int64_t blockSize;
    int64_t vlFp32;
    int64_t vlFp16;
};

constexpr int64_t DOUBLE_BUFFER = 2;

constexpr int64_t FLOAT32_BYTES = 4;
constexpr int64_t FLOAT16_BYTES = 2;
constexpr int64_t DATA_BLOCK_COUNT = 16;
constexpr int64_t MAX_A_LEN = 160;
constexpr int64_t MIN_A_LEN = 5;

constexpr int64_t DIM_NUM_ONE = 1;
constexpr int64_t MAX_DIMS = 8;
constexpr int32_t BATCH_INVARIANT_LEVEL = 3;

// binary add
constexpr int64_t CONST_ZERO = 0;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_THREE = 3;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_FIVE = 5;
constexpr int64_t CONST_SIX = 6;
constexpr int64_t CONST_SEVEN = 7;
constexpr int64_t CONST_EIGHT = 8;
constexpr int64_t CONST_SIXTEEN = 16;
constexpr int64_t CONST_SIXTY_THREE = 63;
constexpr int64_t SCALE_COEF_TWO = 2;
constexpr int64_t SCALE_COEF_FOUR = 4;
constexpr int64_t SCALE_COEF_EIGHT = 8;
const uint64_t ULONG_BIT_LEN = 64;

constexpr uint16_t ROW_ZERO = 0;
constexpr uint16_t ROW_ONE = 1;
constexpr uint16_t ROW_TWO = 2;
constexpr uint16_t ROW_THREE = 3;
constexpr uint16_t ROW_FOUR = 4;
constexpr uint16_t ROW_FIVE = 5;
constexpr uint16_t ROW_SIX = 6;
constexpr uint16_t ROW_SEVEN = 7;

constexpr uint32_t ROW_TWO_OFFSET = 2;
constexpr uint32_t ROW_THREE_OFFSET = 3;
constexpr uint32_t ROW_FOUR_OFFSET = 4;
constexpr uint32_t ROW_FIVE_OFFSET = 5;
constexpr uint32_t ROW_SIX_OFFSET = 6;
constexpr uint32_t ROW_SEVEN_OFFSET = 7;

class SoftmaxV2TilingBase : virtual public TilingBaseClass {
public:
    explicit SoftmaxV2TilingBase(gert::TilingContext* context) : TilingBaseClass(context) {}
    void Reset(gert::TilingContext* context) override { TilingBaseClass::Reset(context); }
    ~SoftmaxV2TilingBase() override = default;

protected:
    bool IsCapable() override { return false; }

    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override { return ge::GRAPH_SUCCESS; }
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override { return 0; }
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override
    {
        // 计算workspace大小
        auto platformInfo = context_->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        workspaceSize_ = 0;
        return ge::GRAPH_SUCCESS;
    }
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override { return ge::GRAPH_SUCCESS; }

    bool CanUseFastArch35() const
    {
        // LogSoftmaxV2 shares these tilers and has no half_to_float attribute.
        const auto* nodeType = context_->GetNodeType();
        auto platform = context_->GetPlatformInfo();
        return platform != nullptr && nodeType != nullptr && std::strcmp(nodeType, "SoftmaxV2") == 0 &&
               !enableBatchInvariant_ && !halfToFloat_ && a1_ > 0 && xDtype_ == yDtype_ &&
               (xDtype_ == ge::DT_FLOAT || xDtype_ == ge::DT_BF16) &&
               platform_ascendc::PlatformAscendC(platform).GetCurNpuArch() == NpuArch::DAV_3510;
    }

    static constexpr int64_t FAST_VECTOR_WIDTH = 64;
    static constexpr int64_t FAST_TILE_ELEMENTS = 16384;
    static constexpr int64_t FAST_MAX_ROWS = 16;
    static constexpr int64_t FAST_WIDE_TILE = 8192;

    bool IsStreamWidth() const { return r_ >= FAST_VECTOR_WIDTH && r_ <= FAST_WIDE_TILE; }

    bool IsWideStream() const { return r_ > 1024; }

    bool CanUseFastRows() const
    {
        if (a0_ != 1 || r_ <= 0 || r_ > FAST_TILE_ELEMENTS || !CanUseFastArch35() ||
            aicoreParams_.ubSize < static_cast<uint64_t>(FAST_TILE_ELEMENTS * (2 * xDtypeSize_ + FLOAT32_BYTES))) {
            return false;
        }
        if (IsStreamWidth()) {
            return true;
        }
        const int64_t capacity = FAST_TILE_ELEMENTS / Ops::Base::CeilAlign(r_, FAST_VECTOR_WIDTH);
        return a1_ <= static_cast<int64_t>(aicoreParams_.numBlocks) * std::min(FAST_MAX_ROWS, capacity);
    }

    ge::graphStatus CheckFormatValid();
    virtual ge::graphStatus GetAndCheckDtypes();
    virtual ge::graphStatus GetDimsAndCheckShapeValid();
    ge::graphStatus GetAndCheckAxes();

    std::string VectorToString(const std::vector<int64_t>& s);
    std::string VectorToString(const int64_t* s, int64_t size);

    int64_t usedCoreNums_;
    int64_t blockSize_;
    int64_t vlFp32_;
    int64_t vlFp16_;

    ge::DataType xDtype_{ge::DataType::DT_FLOAT};
    ge::DataType yDtype_{ge::DataType::DT_FLOAT};
    int64_t xDtypeSize_{0};
    int64_t yDtypeSize_{0};

    int64_t xShapeSize_;
    std::vector<int64_t> xShape_;

    int64_t a1_{DIM_NUM_ONE};
    int64_t r_{DIM_NUM_ONE};
    int64_t a0_{DIM_NUM_ONE};

    int64_t reduceAxes_;
    bool halfToFloat_;
    bool enableBatchInvariant_{false};
};

// ar小尾轴
class SoftmaxV2TilingArSmallR : virtual public SoftmaxV2TilingBase {
public:
    explicit SoftmaxV2TilingArSmallR(gert::TilingContext* context)
        : TilingBaseClass(context), SoftmaxV2TilingBase(context)
    {}
    ~SoftmaxV2TilingArSmallR() override = default;

    void Reset(gert::TilingContext* context) override { SoftmaxV2TilingBase::Reset(context); }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

protected:
    SoftmaxV2ArSmallRTilingData tilingData_;
};

// ar全载
class SoftmaxV2TilingAR : virtual public SoftmaxV2TilingBase {
public:
    explicit SoftmaxV2TilingAR(gert::TilingContext* context) : TilingBaseClass(context), SoftmaxV2TilingBase(context) {}
    ~SoftmaxV2TilingAR() override = default;

    void Reset(gert::TilingContext* context) override { SoftmaxV2TilingBase::Reset(context); }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

protected:
    SoftmaxV2ARTilingData tilingData_;

    int64_t DenseBatch() const { return xDtype_ == ge::DT_FLOAT ? 6 : 5; }

    bool UseResidentRows() const
    {
        // The generic tile handles 16 rows per core. Above that, each
        // partition holds four transfers of four register batches.
        const int64_t cores = aicoreParams_.numBlocks;
        return r_ == 256 && a1_ > 16 * cores && a1_ <= 16 * DenseBatch() * cores;
    }

    bool UseStream() const
    {
        // Padded register tiles above 256 mask up to four vectors.
        const int64_t align = r_ > 256 && !IsWideStream() ? 4 * FAST_VECTOR_WIDTH : FAST_VECTOR_WIDTH;
        const int64_t stride = Ops::Base::CeilAlign(r_, align);
        const int64_t elements = IsWideStream() ? FAST_WIDE_TILE : 4096;
        const int64_t cores = aicoreParams_.numBlocks;
        return IsStreamWidth() && a1_ > (elements / stride) * cores && !UsePackedRows() && !UseAligned64Rows() &&
               !UseResidentRows();
    }

    bool UseAligned64Rows() const
    {
        const int64_t cores = aicoreParams_.numBlocks;
        return r_ == 128 && a1_ % 64 == 0 && a1_ > 32 * cores && a1_ <= 64 * cores;
    }

    bool UsePackedRows() const
    {
        const int64_t cores = aicoreParams_.numBlocks;
        return r_ == 128 && a1_ > 32 * cores && a1_ <= 40 * cores;
    }

    bool isFastAr_{false};
};

// ar重计算
class SoftmaxV2TilingARRecompute : virtual public SoftmaxV2TilingBase {
public:
    explicit SoftmaxV2TilingARRecompute(gert::TilingContext* context)
        : TilingBaseClass(context), SoftmaxV2TilingBase(context)
    {}
    ~SoftmaxV2TilingARRecompute() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus BinarySummationTiling();
    int64_t Lcm(const int64_t a, const int64_t b);
    int64_t FindNearestPower2(const int64_t value);
    int64_t Gcd(int64_t a, int64_t b);

private:
    SoftmaxV2ArRecomputeTilingData tilingData_;

    int64_t ubFlexible_ = 0;
    int64_t baseFactor_ = 0;
    int64_t aLoopCountCeil_ = 0;
    int64_t aLoopCountFloor_ = 0;
};

// ara 全载
class SoftmaxV2ARATiling : virtual public SoftmaxV2TilingBase {
public:
    explicit SoftmaxV2ARATiling(gert::TilingContext* context) : TilingBaseClass(context), SoftmaxV2TilingBase(context)
    {}
    ~SoftmaxV2ARATiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus BinaryAddTiling();

private:
    SoftmaxV2ARATilingData tilingData_;
    bool isFastAra_{false};

    int64_t a0TileBase_;
    int64_t tileA0Len_;
    int64_t totalTiles_;
    int64_t tilesPerCore_;

    int64_t binaryAddQuotient_{0};
};

// ara重计算
class SoftmaxV2ARARecomputeTiling : virtual public SoftmaxV2TilingBase {
public:
    explicit SoftmaxV2ARARecomputeTiling(gert::TilingContext* context)
        : TilingBaseClass(context), SoftmaxV2TilingBase(context)
    {}
    ~SoftmaxV2ARARecomputeTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus ComputeBinaryAddParams();
    int64_t GetCacheID(const int64_t idx);

private:
    SoftmaxV2ARARecomputeTilingData tilingData_;

    // tiling 切分
    int64_t totalTiles_;
    int64_t tilesPerCore_;
    int64_t a0TileBase_;
    int64_t a0Outer_;
    int64_t tileA0Len_;
    int64_t tileA0Tail_;

    // 二分累加
    int64_t binAddRFactor_;
    int64_t binAddRLoop_;
    int64_t binAddRTotalLoop_;
    int64_t binAddRTail_;
    int64_t binAddBasicBlockLoop_;
    int64_t mainFoldCount_;
    int64_t binAddCacheBufferCount_ = 1;
    int64_t binAddResultCacheID_ = 0;
};

extern ge::graphStatus TilingForSoftmaxV2(gert::TilingContext* context);
extern ge::graphStatus TilingPrepareForSoftmaxV2(gert::TilingParseContext* context);

} // namespace optiling

#endif // SOFTMAX_V2_TILING_BASE_H_
