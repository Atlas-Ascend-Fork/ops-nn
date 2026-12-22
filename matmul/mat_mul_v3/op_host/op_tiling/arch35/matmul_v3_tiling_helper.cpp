/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_tiling_helper.cpp
 * \brief
 */

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include "matmul_v3_tiling_helper.h"
#include "../../../op_kernel/arch35/mat_mul_tiling_data.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "platform/platform_infos_def.h"
#include "op_common/op_host/util/op_const_def.h"

using Ops::NN::MathUtil;
namespace {
using namespace optiling;
using namespace optiling::matmul_v3_advanced;
using StrideIndexPairs = std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>;

int64_t StrToIntWithDefault(const std::string& str, int64_t defaultValue)
{
    if (str.empty()) {
        return defaultValue;
    }
    const char* s = str.c_str();
    char* endPtr = nullptr;
    errno = 0;
    long long parsed = std::strtoll(s, &endPtr, 10);
    if (errno != 0 || endPtr == s || *endPtr != '\0' || parsed < 0) {
        return defaultValue;
    }
    return static_cast<int64_t>(parsed);
}

// ------------------------------ CalL1Tiling -------------------------------------------//
void CalL1TilingDefault(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args, MatMulV3RunInfo& runInfo)
{
    bool isKInner = !args.isATrans || args.isBTrans;
    uint64_t totalL1Size = compileInfo.l1Size - (args.hasBias ? runInfo.baseN * DB_SIZE * DATA_SIZE_FP32 : 0UL);
    totalL1Size -= args.hasScale ? runInfo.baseN * sizeof(uint64_t) : 0UL;
    // Shape约束 && issue queue约束
    uint64_t maxStepK = std::min(MathUtil::CeilDivision(args.kValue, runInfo.baseK), 8UL);
    uint64_t kAlignUnit = isKInner ? BASIC_BLOCK_K_512_BYTE / args.aDtypeSize : BASIC_BLOCK_SIZE_16;
    uint64_t resKL1 = 0;
    uint64_t singleMteSize = 0;
    for (uint64_t stepK = 1; stepK <= maxStepK; stepK++) {
        uint64_t curKL1 = runInfo.baseK * stepK;
        uint64_t aL1Size = runInfo.baseM * curKL1 * args.aDtypeSize;
        uint64_t bL1Size = runInfo.baseN * curKL1 * args.bDtypeSize;
        if ((aL1Size + bL1Size) * DB_SIZE > totalL1Size ||
            std::max(aL1Size, bL1Size) * DB_SIZE * NUM_TWO > compileInfo.l1Size) {
            break;
        }
        bool condNoRes = resKL1 == 0;
        bool condKAlign256B = curKL1 % (BASIC_BLOCK_K_256_BYTE / args.aDtypeSize) == 0;
        bool condKAlign = resKL1 % kAlignUnit != 0 &&
                          (condKAlign256B || (!condKAlign256B && singleMteSize < L1_SINGLE_SIZE_LIMIT));
        bool condMteSize = resKL1 % kAlignUnit == 0 && curKL1 % kAlignUnit == 0 && singleMteSize < L1_SINGLE_SIZE_LIMIT;
        if (condNoRes || condKAlign || condMteSize) {
            resKL1 = curKL1;
            singleMteSize = std::max(aL1Size, bL1Size);
        }
    }
    runInfo.stepKa = resKL1 / runInfo.baseK;
    runInfo.stepKb = resKL1 / runInfo.baseK;
    runInfo.depthA1 = runInfo.stepKa * DB_SIZE;
    runInfo.depthB1 = runInfo.stepKb * DB_SIZE;
    runInfo.singleCoreM = runInfo.baseM;
    runInfo.singleCoreN = runInfo.baseN;
    return;
}

void CalL1Tiling310P(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args, MatMulV3RunInfo& runInfo)
{
    runInfo.stepM = 1UL;
    runInfo.stepN = 1UL;
    runInfo.depthA1 = 16UL; // 16 is full use l1 space
    runInfo.depthB1 = 16UL; // 16 is full use l1 space
    runInfo.singleCoreM = runInfo.baseM;
    runInfo.singleCoreN = runInfo.baseN;

    if (args.aFormat == ge::FORMAT_ND || args.bFormat == ge::FORMAT_ND) {
        runInfo.depthA1 = 6UL; // 6为经验值
        runInfo.depthB1 = 6UL; // 6为经验值
    }
    runInfo.stepKa = runInfo.depthA1 / DB_SIZE;
    runInfo.stepKb = runInfo.depthB1 / DB_SIZE;
    if ((args.aFormat == ge::FORMAT_FRACTAL_NZ) && (args.bFormat == ge::FORMAT_FRACTAL_NZ)) {
        // ka全载
        if (args.mValue <= runInfo.baseM) {
            runInfo.baseM = args.mValue;
            if (runInfo.baseM * args.kValue * args.aDtypeSize < (compileInfo.l1Size / NUM_TWO)) {
                runInfo.depthA1 = MathUtil::CeilDivision(args.kValue, runInfo.baseK);
                runInfo.stepKa = runInfo.depthA1;
            }
        }
        // kb全载
        if (args.nValue <= runInfo.baseN) {
            runInfo.baseN = args.nValue;
            if (runInfo.baseN * args.kValue * args.bDtypeSize < (compileInfo.l1Size / NUM_TWO)) {
                runInfo.depthB1 = MathUtil::CeilDivision(args.kValue, runInfo.baseK);
                runInfo.stepKb = runInfo.depthB1;
            }
        }
    }
    return;
}

using CalL1TilingFunc = void (*)(const MatmulV3CompileInfo&, const MatMulV3Args&, MatMulV3RunInfo&);

const static std::map<NpuArch, CalL1TilingFunc> CalL1TilingFuncMap = {
    {NpuArch::DAV_2002, CalL1Tiling310P},
};

// ------------------------------ ResetBase -------------------------------------------//
void ResetBaseDefault(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args, MatMulV3RunInfo& runInfo)
{
    runInfo.usedCoreNum = compileInfo.aicNum;
    runInfo.baseM = BASIC_BLOCK_SIZE_128;
    runInfo.baseN = BASIC_BLOCK_SIZE_256; // 256 is better base
    runInfo.baseK = BASIC_BLOCK_K_128_BYTE / args.aDtypeSize;
    runInfo.stepM = BASE_STEP;
    runInfo.stepN = BASE_STEP;
    runInfo.iterateOrder = ITER_COL_FIRST;
    runInfo.dbL0C = DB_OFF_SIZE;
    runInfo.singleCoreK = args.kValue;
    runInfo.singleCoreM = runInfo.baseM;
    runInfo.singleCoreN = runInfo.baseN;
    runInfo.mBaseTailSplitCnt = INIT_SPLIT_CNT;
    runInfo.nBaseTailSplitCnt = INIT_SPLIT_CNT;
    runInfo.tailInfo.mTailMain = INIT_SPLIT_VALUE;
    runInfo.tailInfo.nTailMain = INIT_SPLIT_VALUE;
}

void ResetBaseDav3510(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args, MatMulV3RunInfo& runInfo)
{
    ResetBaseDefault(compileInfo, args, runInfo);
    runInfo.baseM = BASIC_BLOCK_SIZE_256;
    runInfo.singleCoreM = runInfo.baseM;
}

using ResetBaseFunc = void (*)(const MatmulV3CompileInfo&, const MatMulV3Args&, MatMulV3RunInfo&);

const static std::map<NpuArch, ResetBaseFunc> ResetBaseFuncMap = {
    {Ops::Base::DAV_3510, ResetBaseDav3510},
    {Ops::Base::DAV_9201, ResetBaseDav3510},
    {Ops::Base::DAV_9202, ResetBaseDav3510},
};

// ------------------------------ GetL0C2Out -------------------------------------------//
MatMulV3L0C2Out GetL0C2OutDefault(const MatmulV3CompileInfo& /* compileInfo */, const MatMulV3Args& /* args */,
                                  MatMulV3RunInfo& /* runInfo */, bool /* isSplitK */,
                                  fe::PlatFormInfos* /* platformInfo */)
{
    return MatMulV3L0C2Out::ON_THE_FLY;
}

MatMulV3L0C2Out GetL0C2OutDav3510(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                  MatMulV3RunInfo& runInfo, bool isSplitK, fe::PlatFormInfos* /* platformInfo */)
{
    bool isValidMKN = args.kValue <= BASIC_BLOCK_SIZE_256 && args.mValue >= BASIC_BLOCK_SIZE_256;
    uint64_t mCnt = MathUtil::CeilDivision(args.mValue, runInfo.singleCoreM);
    uint64_t nCnt = MathUtil::CeilDivision(args.nValue, runInfo.singleCoreN);
    // make sure the fixpipe stream is large enough to be bound
    bool isMultiRound = mCnt * nCnt > compileInfo.aicNum;
    uint64_t cDtypeSize = ge::GetSizeByDataType(args.cType);
    // 128: SMALL_SHAPE_LOWER_THRES
    bool isUnalignedN = args.nValue * cDtypeSize % 128UL != 0 && args.nValue * cDtypeSize > BASIC_BLOCK_SIZE_256;
    bool fixpipeBound = isValidMKN && isMultiRound && isUnalignedN;
    if (!fixpipeBound || (compileInfo.aivNum != (compileInfo.aicNum * NUM_TWO)) || isSplitK) {
        return MatMulV3L0C2Out::ON_THE_FLY;
    }
    if (args.cType == ge::DT_FLOAT) {
        runInfo.splitM = true;
        return MatMulV3L0C2Out::ND_FIXPIPE_1_2;
    }
    return MatMulV3L0C2Out::ND_FIXPIPE_1_1;
}

// 全 dtype 统一走 ND_FIXPIPE_1_1
MatMulV3L0C2Out GetL0C2OutDav9201(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                  MatMulV3RunInfo& runInfo, bool isSplitK, fe::PlatFormInfos* platformInfo)
{
    if (platformInfo == nullptr) {
        OP_LOGW(args.opName, "platformInfo is null");
        return MatMulV3L0C2Out::ON_THE_FLY;
    }
    if (isSplitK) {
        return MatMulV3L0C2Out::ON_THE_FLY;
    }
    uint64_t cDtypeSize = ge::GetSizeByDataType(args.cType);
    bool isUnalignedN = args.nValue * cDtypeSize % 128UL != 0 && args.nValue * cDtypeSize > BASIC_BLOCK_SIZE_256;
    uint64_t mCnt = MathUtil::CeilDivision(args.mValue, runInfo.singleCoreM);
    uint64_t nCnt = MathUtil::CeilDivision(args.nValue, runInfo.singleCoreN);
    bool isMultiRound = mCnt * nCnt > compileInfo.aicNum;
    double hbmBW = MatMulV3TilingHelper::GetHbmBW(static_cast<int64_t>(compileInfo.aicNum), compileInfo, platformInfo);
    double coreFreq = MatMulV3TilingHelper::GetCoreFreq(platformInfo);
    double fixpBoundEdge = static_cast<double>(
        MathUtil::CeilDivision(args.mValue * args.nValue, args.mValue + args.nValue));
    bool isFixpDominantMte2 = static_cast<double>(args.kValue) <= fixpBoundEdge;
    double singleCoreComputePower = coreFreq * NUM_EIGHT;
    bool isFP32 = args.aType == ge::DT_FLOAT && !args.isHf32;
    if (isFP32) {
        singleCoreComputePower /= BASIC_BLOCK_SIZE_16;
    }
    double computePower = singleCoreComputePower * compileInfo.aicNum;
    double cubeLeFixpEdge = static_cast<double>(cDtypeSize) * computePower * BASIC_BLOCK_K_512_BYTE /
                            (hbmBW * TIME_CONVERT_UNIT);
    bool isCubeLeFixp = static_cast<double>(args.kValue) <= cubeLeFixpEdge;
    bool fixpipeBound = isUnalignedN && isMultiRound && isFixpDominantMte2;
    if (runInfo.cubeBoundParam <= runInfo.cubeBoundEdge) {
        fixpipeBound = isCubeLeFixp && fixpipeBound;
    }
    if (!fixpipeBound) {
        return MatMulV3L0C2Out::ON_THE_FLY;
    }
    return MatMulV3L0C2Out::ND_FIXPIPE_1_1;
}

using GetL0C2OutFunc = MatMulV3L0C2Out (*)(const MatmulV3CompileInfo&, const MatMulV3Args&, MatMulV3RunInfo&, bool,
                                           fe::PlatFormInfos*);

const static std::map<NpuArch, GetL0C2OutFunc> GetL0C2OutFuncMap = {
    {Ops::Base::DAV_3510, GetL0C2OutDav3510},
    {Ops::Base::DAV_9201, GetL0C2OutDav9201},
    {Ops::Base::DAV_9202, GetL0C2OutDav9201},
};

double GetFixpipeBoundEdge(const MatMulV3Args& args, double hbmBW, double l2BW)
{
    return (args.mValue * args.nValue * hbmBW) / ((args.mValue + args.nValue) * l2BW);
}

uint64_t GetMaxBaseWithLimit(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                             uint64_t baseMNBufferLimit, uint64_t baseAlignUnit, bool isRightMatrix, bool isMemoryBound)
{
    uint64_t shapeValue = isRightMatrix ? args.nValue : args.mValue;
    // baseK限制，cube bound场景需要掩盖fixp，约束baseK至少128B，其他场景不做约束
    uint64_t kAlignValue = ops::CeilAlign(args.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t kLimitValue = isMemoryBound ? BASIC_BLOCK_SIZE_16 : BASIC_BLOCK_K_128_BYTE / args.aDtypeSize;
    uint64_t minKL0 = std::min(kLimitValue, kAlignValue) * args.aDtypeSize;
    // L0 buffer限制
    uint64_t maxBaseMNWithBuffer = baseMNBufferLimit / DATA_SIZE_FP32 / BASIC_BLOCK_SIZE_16;
    uint64_t maxBaseBlock = std::min(compileInfo.l0ASize / DB_SIZE / minKL0, maxBaseMNWithBuffer);
    // bias table约束
    if (isRightMatrix && args.hasBias) {
        maxBaseBlock = std::min(maxBaseBlock, compileInfo.btSize / DB_SIZE / DATA_SIZE_FP32);
    }
    // K内轴时，要求kL1至少256B对齐；有效batch为1时按照MatMul处理
    uint64_t kAlignUnit = !args.isATrans || args.isBTrans ?
                              (isMemoryBound && IsMatMulTiling(args, compileInfo.npuArch) ? BASIC_BLOCK_K_256_BYTE :
                                                                                            BASIC_BLOCK_K_512_BYTE) /
                                  args.aDtypeSize :
                              BASIC_BLOCK_SIZE_16;
    uint64_t maxBaseMNWithKInner = compileInfo.l1Size /
                                   (NUM_TWO * DB_SIZE * args.aDtypeSize * std::min(kAlignUnit, kAlignValue));
    maxBaseBlock = std::min(maxBaseBlock, maxBaseMNWithKInner);
    // 输入shape约束
    maxBaseBlock = std::min(ops::CeilAlign(shapeValue, baseAlignUnit), ops::FloorAlign(maxBaseBlock, baseAlignUnit));
    if (shapeValue < baseAlignUnit) {
        maxBaseBlock = std::min(maxBaseBlock, ops::CeilAlign(shapeValue, BASIC_BLOCK_SIZE_16));
    }
    return maxBaseBlock;
}

static double GetBalanceRateWithTail(const MatMulV3Args& args, NpuArch npuArch, uint64_t usedCoreNum, uint64_t baseM,
                                     uint64_t baseN)
{
    // 考虑尾轮优化负载均衡率，仅针对cubebound场景生效
    uint64_t batch = IsMatMulTiling(args, npuArch) ? 1UL : args.batchInfo->batchA;
    uint64_t mCnt = MathUtil::CeilDivision(args.mValue, baseM);
    uint64_t nCnt = MathUtil::CeilDivision(args.nValue, baseN);
    uint64_t totalRound = batch * mCnt * nCnt;
    uint64_t mainRound = MathUtil::CeilDivision(totalRound, usedCoreNum) - 1;
    uint64_t tailCnt = totalRound - usedCoreNum * mainRound;
    uint64_t totalTailSplit = ops::FloorDiv(usedCoreNum, tailCnt);
    if (args.mValue <= BASIC_BLOCK_SIZE_16) {
        baseM = args.mValue;
    }
    if (args.nValue <= BASIC_BLOCK_SIZE_16) {
        baseN = args.nValue;
    }
    double totalWork = static_cast<double>(batch) * args.mValue * args.nValue / usedCoreNum;
    double naiveRate = totalWork / ((mainRound + 1) * baseM * baseN);
    if (mainRound == 0 || ops::FloorDiv(baseM * baseN, totalTailSplit) < MIN_TATL_BLOCK_SIZE ||
        !IsMatMulTiling(args, npuArch)) {
        return naiveRate;
    }
    // 真实尾块切分（128B 约束，与CalTailBasicBlock 一致
    uint64_t mTail = 1UL;
    uint64_t nTail = 1UL;
    while ((mTail + 1UL) * nTail * tailCnt <= usedCoreNum &&
           (!args.isATrans || MathUtil::CeilDivision(baseM, mTail) * args.aDtypeSize > BASIC_BLOCK_K_128_BYTE)) {
        mTail += 1UL;
        if (mTail * (nTail + 1UL) * tailCnt <= usedCoreNum &&
            (args.isBTrans || MathUtil::CeilDivision(baseN, nTail) * args.bDtypeSize > BASIC_BLOCK_K_128_BYTE)) {
            nTail += 1UL;
        }
    }
    totalTailSplit = mTail * nTail;
    return totalWork / ((mainRound + static_cast<double>(1) / totalTailSplit) * baseM * baseN);
}

static void GetBaseK(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args, MatMulV3RunInfo& runInfo)
{
    uint64_t kValueAlign = ops::CeilAlign(static_cast<uint64_t>(args.kValue), BASIC_BLOCK_SIZE_16);
    uint64_t maxBaseK = compileInfo.l0ASize / DB_SIZE / args.aDtypeSize / std::max(runInfo.baseM, runInfo.baseN);
    if (kValueAlign <= maxBaseK) {
        runInfo.baseK = kValueAlign;
        return;
    }
    if (args.isATrans && !args.isBTrans) {
        runInfo.baseK = ops::FloorAlign(maxBaseK, BASIC_BLOCK_SIZE_16);
        return;
    }
    if (maxBaseK * args.aDtypeSize >= BASIC_BLOCK_K_256_BYTE) {
        runInfo.baseK = ops::FloorAlign(maxBaseK, BASIC_BLOCK_K_256_BYTE / args.aDtypeSize);
        return;
    }
    std::vector<uint64_t> baseKCandidate = {128, 64, 32, 16};
    for (uint64_t baseK : baseKCandidate) {
        if (maxBaseK >= baseK) {
            runInfo.baseK = baseK;
            return;
        }
    }
}

// 非驻留侧的 L1 搬入按 256 B 对齐估算。
constexpr uint64_t RESIDENT_STREAM_ALIGNMENT_BYTES = BASIC_BLOCK_K_256_BYTE;
// 非驻留侧双缓冲，每份缓冲区至少预留 64 KiB。
constexpr uint64_t MIN_STREAM_L1_BUFFER_BYTES = 64UL * KB_SIZE;

constexpr uint64_t MIN_RESIDENT_BYTES = 16384;
// 普通分片至少达到带宽表的饱和档。
constexpr uint64_t MIN_STREAM_TRANSFER_BYTES = 64UL * KB_SIZE;
constexpr uint64_t MIN_STREAM_K_ELEMENTS = ALIGN_128 / DATA_SIZE_FP16;
constexpr uint64_t MAX_STREAM_K_STEPS = 4;
constexpr uint64_t STREAM_ALIGNMENT_ELEMENTS = RESIDENT_STREAM_ALIGNMENT_BYTES / DATA_SIZE_FP16;

// 按分片字节数和连续内轴宽度插值得到相对搬移效率。
inline double StreamImportEfficiency(uint64_t bytes, uint64_t rowBytes)
{
    constexpr uint64_t IMPORT_SIZE_BYTES[] = {4096, 8192, 16384, 65536};
    constexpr uint64_t IMPORT_D_VALUES_BYTES[2] = {128, 256};
    // 行对应分片字节数，列对应连续内轴宽度。
    constexpr double IMPORT_BANDWIDTH_RATIOS[std::size(IMPORT_SIZE_BYTES)][2] = {
        {0.30, 0.35}, {0.55, 0.60}, {0.60, 0.90}, {0.60, 1.00}};
    // 按分片字节数插值后，保留两个内轴宽度档位的效率。
    double ratios[2];
    for (uint32_t row = 0; row < std::size(ratios); ++row) {
        ratios[row] = IMPORT_BANDWIDTH_RATIOS[std::size(IMPORT_SIZE_BYTES) - 1][row];
        if (bytes < IMPORT_SIZE_BYTES[0]) {
            ratios[row] = IMPORT_BANDWIDTH_RATIOS[0][row] * bytes / IMPORT_SIZE_BYTES[0];
            continue;
        }
        for (uint32_t i = 1; i < std::size(IMPORT_SIZE_BYTES); ++i) {
            if (bytes <= IMPORT_SIZE_BYTES[i]) {
                const double weight = std::log2(static_cast<double>(bytes) / IMPORT_SIZE_BYTES[i - 1]) /
                                      std::log2(static_cast<double>(IMPORT_SIZE_BYTES[i]) / IMPORT_SIZE_BYTES[i - 1]);
                ratios[row] = IMPORT_BANDWIDTH_RATIOS[i - 1][row] +
                              weight * (IMPORT_BANDWIDTH_RATIOS[i][row] - IMPORT_BANDWIDTH_RATIOS[i - 1][row]);
                break;
            }
        }
    }
    if (rowBytes < IMPORT_D_VALUES_BYTES[0]) {
        return ratios[0] * rowBytes / IMPORT_D_VALUES_BYTES[0];
    }
    const double weight = std::min(1.0, static_cast<double>(rowBytes - IMPORT_D_VALUES_BYTES[0]) /
                                            (IMPORT_D_VALUES_BYTES[1] - IMPORT_D_VALUES_BYTES[0]));
    return ratios[0] + (ratios[1] - ratios[0]) * weight;
}

// 以完整行首偏移周期的平均搬移量估算效率，假定跨界数据不复用。
// rowBytes 是分片每行的有效字节数，pitchBytes 是 GM 中相邻行起点的字节距离。
inline double StreamAlignmentEfficiency(uint64_t rowBytes, uint64_t pitchBytes)
{
    // 用非驻留侧候选的 256 B 对齐粒度估算搬移覆盖范围。
    constexpr uint64_t alignment = RESIDENT_STREAM_ALIGNMENT_BYTES;
    // 行跨度与对齐粒度的最大公约数，是周期内可能偏移值的间隔。
    const uint64_t offsetStep = std::gcd(pitchBytes, alignment);
    // 行首偏移周期
    const uint64_t rowPeriod = alignment / offsetStep;
    // 每行有效宽度向上对齐后留下的空余字节，已对齐时为 0。
    const uint64_t paddingBytes = (alignment - rowBytes % alignment) % alignment;
    // 周期内偏移是 offsetStep 的各个倍数，超过补齐字节数才多覆盖一个对齐单元。
    const uint64_t extraRows = rowPeriod - (paddingBytes / offsetStep + 1);
    const double extraRatio = static_cast<double>(extraRows) / rowPeriod;
    // 效率 = 有效字节数 / (有效字节数 + 补齐字节数 + 跨界比例 * 对齐粒度)。
    return rowBytes / (rowBytes + paddingBytes + extraRatio * alignment);
}

inline bool CheckResidentL1Budget(uint64_t l1Bytes, uint64_t residentBytes)
{
    // 驻留侧和非驻留侧各用双缓冲，residentBytes 为驻留侧单份缓冲区的对齐后大小。
    constexpr uint64_t streamReserve = DB_SIZE * MIN_STREAM_L1_BUFFER_BYTES;
    return l1Bytes >= streamReserve && residentBytes <= (l1Bytes - streamReserve) / DB_SIZE;
}

uint64_t GetResidentBlockCost(uint64_t streamDim, uint64_t streamL1, uint64_t residentL1)
{
    // 分块开销 qR + (qL - D)：q 为输出块数，R 为驻留轴宽，qL - D 为尾块补齐长度。
    const uint64_t blockCount = MathUtil::CeilDivision(streamDim, streamL1);
    return blockCount * (streamL1 + residentL1) - streamDim;
}

struct ResidentScore {
    double importCost = std::numeric_limits<double>::infinity();
    uint64_t blockCost = 0;
    bool l0cPingPong = false;
    bool outputAligned = false;

    bool IsBetterThan(const ResidentScore& other) const
    {
        // 依次比较搬入估时、分块开销、L0C 双缓冲和 C 写出对齐。
        if (importCost != other.importCost) {
            return importCost < other.importCost;
        }
        if (blockCost != other.blockCost) {
            return blockCost < other.blockCost;
        }
        if (l0cPingPong != other.l0cPingPong) {
            return l0cPingPong;
        }
        return outputAligned && !other.outputAligned;
    }
};

// 转置仅改变连续内轴的选择，NN/NT/TN/TT 复用同一套枚举与计分。
double StreamImportCost(uint64_t streamDim, uint64_t kValue, uint64_t streamL1, uint64_t kL1, bool kInner)
{
    // 驻留侧成本对所有候选相同，不参与评分，避免累加舍入影响同分排序。
    double cost = 0.0;
    const uint64_t pitchBytes = DATA_SIZE_FP16 * (kInner ? kValue : streamDim);
    // 非驻留轴和 K 轴均按 [普通块, 尾块] 记录长度与数量。
    const uint64_t streamLengths[] = {streamL1, streamDim % streamL1};
    const uint64_t streamCounts[] = {streamDim / streamL1, streamDim % streamL1 != 0 ? 1UL : 0UL};
    const uint64_t kLengths[] = {kL1, kValue % kL1};
    const uint64_t kCounts[] = {kValue / kL1, kValue % kL1 != 0 ? 1UL : 0UL};
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            // 空尾块不能参与效率计算，否则零字节除以零效率会产生NaN。
            if (streamCounts[i] == 0 || kCounts[j] == 0) {
                continue;
            }
            const uint64_t bytes = DATA_SIZE_FP16 * streamLengths[i] * kLengths[j];
            // 本次分片的有效行宽，尾块取实际宽度。
            const uint64_t rowBytes = DATA_SIZE_FP16 * (kInner ? kLengths[j] : streamLengths[i]);
            const double alignmentEfficiency = StreamAlignmentEfficiency(rowBytes, pitchBytes);
            cost += streamCounts[i] * kCounts[j] * bytes /
                    (StreamImportEfficiency(bytes, rowBytes) * alignmentEfficiency);
        }
    }
    return cost;
}

} // namespace

namespace optiling {
namespace matmul_v3_advanced {

double MatMulV3TilingHelper::GetCubeBoundEdge(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                              uint64_t batchNum, double hbmBW, double l2BW, double computePower)
{
    const double cmr = (static_cast<double>(args.mValue) + args.nValue) /
                       (static_cast<double>(args.mValue) * args.nValue);
    const double l2CacheUsage = std::max(
        static_cast<double>(batchNum * (args.mValue + args.nValue) * args.kValue * args.aDtypeSize) /
            compileInfo.l2Size,
        1.0);
    return l2BW / computePower + l2CacheUsage * (1 - l2BW / hbmBW) * cmr - (1 + l2BW / hbmBW) / args.kValue;
}

bool MatMulV3TilingHelper::CheckBatchedFullLoadBenefit(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                                       uint64_t mL1, uint64_t nL1, fe::PlatFormInfos* platformInfo)
{
    if (mL1 == 0 || nL1 == 0) {
        return false;
    }
    const double hbmBW = GetHbmBW(static_cast<int64_t>(compileInfo.aicNum), compileInfo, platformInfo);
    const double l2BW = GetL2BW(static_cast<int64_t>(compileInfo.aicNum), compileInfo, platformInfo);
    constexpr double MIN_ASW_READ_SAVING_RATIO = 0.01;
    const uint64_t mCnt = MathUtil::CeilDivision(static_cast<uint64_t>(args.mValue), mL1);
    const uint64_t nCnt = MathUtil::CeilDivision(static_cast<uint64_t>(args.nValue), nL1);
    const double m = static_cast<double>(args.mValue);
    const double n = static_cast<double>(args.nValue);
    // 首读按 HBM，重复读按 L2 估时；两项约去共有的 batch、K 和元素字节数。
    const double firstReadTime = (m + n) / hbmBW;
    const double repeatedReadTime = (m * (nCnt - 1) + n * (mCnt - 1)) / l2BW;
    if (repeatedReadTime <= MIN_ASW_READ_SAVING_RATIO * (firstReadTime + repeatedReadTime)) {
        return false;
    }
    const double computePower = GetCoreFreq(platformInfo) * NUM_EIGHT * compileInfo.aicNum;
    const double cubeBoundEdge = GetCubeBoundEdge(compileInfo, args, args.batchInfo->batchA, hbmBW, l2BW,
                                                  computePower) *
                                 GetCubeBoundRatio(compileInfo);
    // A、B 每个 batch 各读一次，读量等效为 ASW 的 baseM=M、baseN=N。
    const double cubeBoundParam = 1.0 / args.mValue + 1.0 / args.nValue;
    return cubeBoundParam > cubeBoundEdge && args.kValue >= GetFixpipeBoundEdge(args, hbmBW, l2BW);
}

L2CacheMode MatMulV3TilingHelper::SelectBatchedFullLoadL2CacheMode(const MatmulV3CompileInfo& compileInfo,
                                                                   fe::PlatFormInfos* platformInfo,
                                                                   L2CacheMode cacheMode, L2CacheMode residentDisable)
{
    // L2 相对 HBM 的带宽优势不足时，A、B 均绕过 L2。
    constexpr double MIN_L2_TO_HBM_BW_RATIO = 2.0;
    const auto aicNum = static_cast<int64_t>(compileInfo.aicNum);
    const double hbmBW = GetHbmBW(aicNum, compileInfo, platformInfo);
    const double l2BW = GetL2BW(aicNum, compileInfo, platformInfo);
    if (l2BW < MIN_L2_TO_HBM_BW_RATIO * hbmBW) {
        return L2CacheMode::ALL_L2_CACHE_DISABLE;
    }
    // 沿用非驻留侧的 L2 配置，强制驻留侧绕过 L2。
    return static_cast<L2CacheMode>(static_cast<uint32_t>(cacheMode) | static_cast<uint32_t>(residentDisable));
}

MatMulV3TilingHelper::BatchedFullLoadPlan MatMulV3TilingHelper::SearchBatchedFullLoadPlan(
    const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args, MatMulV3FullLoad fullLoad)
{
    const bool isAL1 = fullLoad == MatMulV3FullLoad::A_FULL_LOAD;
    const uint64_t residentDim = isAL1 ? args.mValue : args.nValue;
    const uint64_t streamDim = isAL1 ? args.nValue : args.mValue;
    const uint64_t kValue = args.kValue;
    const uint64_t residentL1 = ops::CeilAlign(residentDim, BASIC_BLOCK_SIZE_16);
    const uint64_t kAlignedValue = ops::CeilAlign(kValue, BASIC_BLOCK_SIZE_16);
    const uint64_t residentBytes = DATA_SIZE_FP16 * residentL1 * kAlignedValue;
    if (DATA_SIZE_FP16 * residentDim * kValue < MIN_RESIDENT_BYTES ||
        !CheckResidentL1Budget(compileInfo.l1Size, residentBytes)) {
        return {};
    }

    // 按双缓冲搜索候选，选定切分后再判断非驻留侧能否开启四缓冲。
    const uint64_t remainL1Size = compileInfo.l1Size - DB_SIZE * residentBytes;
    const bool streamKInner = isAL1 ? args.isBTrans : !args.isATrans;
    const uint64_t streamL0Size = isAL1 ? compileInfo.l0BSize : compileInfo.l0ASize;
    const uint64_t residentL0Size = isAL1 ? compileInfo.l0ASize : compileInfo.l0BSize;
    const uint64_t cDtypeSize = isAL1 ? ge::GetSizeByDataType(args.cType) : 0;
    ResidentScore bestScore;
    BatchedFullLoadPlan bestPlan{};
    const uint64_t alignedStreamDim = ops::CeilAlign(streamDim, BASIC_BLOCK_SIZE_16);
    const uint64_t maxStreamL1 = ops::FloorAlign(
        std::min(alignedStreamDim, compileInfo.l0CSize / (DATA_SIZE_FP32 * residentL1)), BASIC_BLOCK_SIZE_16);
    const uint64_t streamL1Step = streamKInner ? BASIC_BLOCK_SIZE_16 : STREAM_ALIGNMENT_ELEMENTS;
    const uint64_t endStreamL1 = ops::CeilAlign(maxStreamL1, streamL1Step);
    for (uint64_t alignedStreamL1 = streamL1Step; alignedStreamL1 <= endStreamL1; alignedStreamL1 += streamL1Step) {
        // 除了对齐分块，允许整轴搬入一次，仍须满足 L0C 容量。
        const uint64_t streamL1 = std::min(alignedStreamL1, alignedStreamDim);
        if (streamL1 > maxStreamL1) {
            break;
        }
        const uint64_t blockCost = GetResidentBlockCost(streamDim, streamL1, residentL1);
        const uint64_t maxKL1WithBuffer = remainL1Size / (DB_SIZE * DATA_SIZE_FP16 * streamL1);
        const uint64_t streamWidth = std::min(streamDim, streamL1);
        const bool l0cPingPong = DB_SIZE * DATA_SIZE_FP32 * streamL1 * residentL1 <= compileInfo.l0CSize;
        const uint64_t maxBaseK = ops::FloorAlign(
            std::min({streamL0Size / (DB_SIZE * DATA_SIZE_FP16 * streamL1),
                      residentL0Size / (DB_SIZE * DATA_SIZE_FP16 * residentL1), kAlignedValue}),
            BASIC_BLOCK_SIZE_16);
        for (uint64_t baseK = BASIC_BLOCK_SIZE_16; baseK <= maxBaseK; baseK += BASIC_BLOCK_SIZE_16) {
            // stepK 上限受到 kValue，L1 容量和最大步数约束。
            const uint64_t maxStepK = std::min(
                {MAX_STREAM_K_STEPS, MathUtil::CeilDivision(kValue, baseK), maxKL1WithBuffer / baseK});
            for (uint64_t stepK = 1; stepK <= maxStepK; ++stepK) {
                const uint64_t kL1 = baseK * stepK;
                const bool validKL1 = kL1 >= kValue || (streamKInner ? kL1 % STREAM_ALIGNMENT_ELEMENTS == 0 :
                                                                       kL1 >= MIN_STREAM_K_ELEMENTS);
                const uint64_t kWidth = std::min(kValue, kL1);
                const uint64_t rowBytes = DATA_SIZE_FP16 * (streamKInner ? kWidth : streamWidth);
                if (!validKL1 || rowBytes < RESIDENT_STREAM_ALIGNMENT_BYTES ||
                    DATA_SIZE_FP16 * streamWidth * kWidth < MIN_STREAM_TRANSFER_BYTES) {
                    continue;
                }
                const ResidentScore score{StreamImportCost(streamDim, kValue, streamL1, kL1, streamKInner), blockCost,
                                          l0cPingPong, isAL1 && streamWidth * cDtypeSize % ALIGN_128 == 0};
                if (score.IsBetterThan(bestScore)) {
                    bestScore = score;
                    bestPlan = {static_cast<uint32_t>(isAL1 ? residentL1 : streamL1),
                                static_cast<uint32_t>(isAL1 ? streamL1 : residentL1), static_cast<uint32_t>(baseK),
                                static_cast<uint32_t>(kL1)};
                }
            }
        }
    }
    return bestPlan;
}

uint64_t MatMulV3TilingHelper::SelectBatchedFullLoadL1BufferNum(const MatmulV3CompileInfo& compileInfo,
                                                                const MatMulV3Args& args,
                                                                const BatchedFullLoadPlan& plan,
                                                                MatMulV3FullLoad fullLoad)
{
    const bool isAL1 = fullLoad == MatMulV3FullLoad::A_FULL_LOAD;
    const uint64_t residentL1 = isAL1 ? plan.mL1 : plan.nL1;
    const uint64_t streamL1 = isAL1 ? plan.nL1 : plan.mL1;
    const uint64_t residentDtypeSize = isAL1 ? args.aDtypeSize : args.bDtypeSize;
    const uint64_t streamDtypeSize = isAL1 ? args.bDtypeSize : args.aDtypeSize;
    const uint64_t residentBytes = residentL1 * ops::CeilAlign(args.kValue, BASIC_BLOCK_SIZE_16) * residentDtypeSize;
    const uint64_t streamBytes = streamL1 * plan.kL1 * streamDtypeSize;
    // 驻留侧保留双缓冲，剩余 L1 可容纳四份非驻留分片时开启四缓冲。
    return DB_SIZE * residentBytes + NUM_FOUR * streamBytes <= compileInfo.l1Size ? NUM_FOUR : DB_SIZE;
}

bool IsMatMulTiling(const MatMulV3Args& args, NpuArch npuArch)
{
    if (!IsNpuArch3510Series(npuArch)) {
        return args.batchInfo == nullptr;
    }
    return args.batchInfo == nullptr ||
           (args.batchInfo->batchA == 1UL && args.batchInfo->batchB == 1UL && args.batchInfo->batchC == 1UL);
}

void MatMulV3TilingHelper::ResetBase(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                     MatMulV3RunInfo& runInfo)
{
    auto iter = (ResetBaseFuncMap.find(compileInfo.npuArch) == ResetBaseFuncMap.end()) ?
                    ResetBaseDefault :
                    ResetBaseFuncMap.at(compileInfo.npuArch);
    iter(compileInfo, args, runInfo);
}

double MatMulV3TilingHelper::GetCubeBoundRatio(const MatmulV3CompileInfo& compileInfo)
{
    if (compileInfo.npuArch == Ops::Base::DAV_9201 || compileInfo.npuArch == Ops::Base::DAV_9202) {
        return CUBE_BOUND_RATIO_DAV_9201;
    }
    return CUBE_BOUND_RATIO_DAV_3510; // 3510: 0.85
}

uint64_t MatMulV3TilingHelper::CalcUbDB(const MatmulV3CompileInfo& compileInfo, uint64_t baseM, uint64_t baseN)
{
    uint64_t ubBufferSize = baseM * baseN * DATA_SIZE_FP32;
    if (compileInfo.npuArch == Ops::Base::DAV_9201 || compileInfo.npuArch == Ops::Base::DAV_9202) {
        // 9201/9202：需双倍UB空间才开启双缓冲
        ubBufferSize *= DB_SIZE;
    }
    return ubBufferSize <= compileInfo.ubSize ? DB_SIZE : 1UL;
}

uint64_t MatMulV3TilingHelper::GetAivToAicRatio(const MatmulV3CompileInfo& compileInfo)
{
    // 3510: AIV数量为AIC的2倍；9201/9202: AIV与AIC数量相等
    return compileInfo.npuArch == Ops::Base::DAV_3510 ? NUM_TWO : NUM_ONE;
}

void MatMulV3TilingHelper::CalL1Tiling(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                       MatMulV3RunInfo& runInfo)
{
    auto iter = (CalL1TilingFuncMap.find(compileInfo.npuArch) == CalL1TilingFuncMap.end()) ?
                    CalL1TilingDefault :
                    CalL1TilingFuncMap.at(compileInfo.npuArch);
    iter(compileInfo, args, runInfo);
}

uint64_t MatMulV3TilingHelper::SelectSplitKBase(const gert::TilingContext* context, uint64_t mValue, uint64_t nValue,
                                                uint64_t kValue, uint64_t baseK)
{
    static const uint64_t splitKBaseList[] = {64, 128, 256, 512, 1024, 2048, 4096, 8192};
    // 一致性场景，M、N不能影响splitKBaseList选择，小MNK提升base仅在非强一致性场景生效
    bool isSmallMNK = ops::CeilAlign(mValue, BASIC_BLOCK_SIZE_16) * ops::CeilAlign(nValue, BASIC_BLOCK_SIZE_16) <=
                          BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 &&
                      kValue < FP32_SPLIT_K_BASE_FACTOR * splitKBaseList[0] * splitKBaseList[0] &&
                      context->GetDeterministicLevel() <= 1;
    if (isSmallMNK) {
        return std::max(splitKBaseList[1], baseK);
    }
    // splitKBase 候选取值列表（升序）。阈值统一由 3*前一个base^2 推导。
    static const int splitKBaseCount = static_cast<int>(sizeof(splitKBaseList) / sizeof(splitKBaseList[0]));
    for (int i = 0; i < splitKBaseCount - 1; ++i) {
        uint64_t threshold = FP32_SPLIT_K_BASE_FACTOR * splitKBaseList[i] * splitKBaseList[i];
        if (kValue < threshold) {
            // 一致性要求不能切k基准不受M/N影响
            return context->GetDeterministicLevel() <= 1 ? std::max(splitKBaseList[i], baseK) : splitKBaseList[i];
        }
    }
    // K >= 3*4096^2
    return std::max(splitKBaseList[splitKBaseCount - 1], baseK);
}

MatMulV3L0C2Out MatMulV3TilingHelper::GetL0C2Out(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                                 MatMulV3RunInfo& runInfo, bool isSplitK,
                                                 fe::PlatFormInfos* platformInfo)
{
    auto iter = (GetL0C2OutFuncMap.find(compileInfo.npuArch) == GetL0C2OutFuncMap.end()) ?
                    GetL0C2OutDefault :
                    GetL0C2OutFuncMap.at(compileInfo.npuArch);
    return iter(compileInfo, args, runInfo, isSplitK, platformInfo);
}

// SK场景需要传入singleCoreK
bool MatMulV3TilingHelper::IsSplitSingleCoreK(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                              bool isTensorApi, uint64_t singleCoreK)
{
    bool isNdFormat = args.aFormat == ge::FORMAT_ND && args.bFormat == ge::FORMAT_ND;
    bool isFp32 = args.aType == ge::DT_FLOAT && args.bType == ge::DT_FLOAT && !args.isHf32;
    uint64_t realSingleCoreK = singleCoreK != 0 ? singleCoreK : args.kValue;
    if (isFp32 && isNdFormat && isTensorApi && (realSingleCoreK >= compileInfo.aicNum * BASIC_BLOCK_SIZE_16)) {
        return true;
    } else {
        return false;
    }
}

bool MatMulV3TilingHelper::IsViewStrideOverflow(int64_t stride0) { return stride0 < 0 || stride0 > INT32_MAX; }

// self 视图 stride(0) 超出 int32 时，tiling 侧 srcNdStride/rowStride 会被截断，按非 slice 处理。
// IsSelfNonContiguous 与 GetSliceInfo 共用，避免两处阈值/取址方式不一致。
bool MatMulV3TilingHelper::IsSelfViewStrideOverflow(const gert::TilingContext* context)
{
    if (context == nullptr) {
        return false;
    }
    auto viewStride = context->GetInputStride(0);
    if (viewStride == nullptr || viewStride->GetDimNum() == 0) {
        return false;
    }
    return IsViewStrideOverflow(viewStride->GetStride(0));
}

bool MatMulV3TilingHelper::IsSelfNonContiguous(const gert::TilingContext* context)
{
    auto selfShape = context->GetInputShape(0)->GetOriginShape();
    auto mat2Shape = context->GetInputShape(1)->GetOriginShape();
    auto selfStorageShape = context->GetInputShape(0)->GetStorageShape();
    size_t selfDimNum = selfShape.GetDimNum();
    size_t mat2DimNum = mat2Shape.GetDimNum();
    // stride(0) 超出 int32 时 tiling 侧会截断 srcNdStride/rowStride，按非 slice 处理
    return !IsSelfViewStrideOverflow(context) && context->InputIsView(0) && selfStorageShape.GetDimNum() == NUM_ONE &&
           (selfDimNum == NUM_THREE && mat2DimNum == NUM_TWO);
}

bool MatMulV3TilingHelper::IsTransposeNonContiguous(const gert::TilingContext* context, uint64_t idx)
{
    if (!context->InputIsView(idx)) {
        return false;
    }
    // 获得stride 然后根据stride判断
    auto inputShape = context->GetInputShape(idx);
    if (inputShape == nullptr) {
        return false;
    }
    auto viewStride = context->GetInputStride(idx);
    if (viewStride == nullptr) {
        return false;
    }
    auto viewShape = inputShape->GetOriginShape();
    int64_t dimNum = viewStride->GetDimNum();
    StrideIndexPairs strideIndexPairs;
    strideIndexPairs.reserve(dimNum);
    auto lastStride = INT64_MAX;
    bool isTranspose = false;
    for (int64_t i = 0; i < dimNum; i++) {
        int64_t curStride = viewStride->GetStride(i);
        if (curStride == 0 || viewShape[i] == 1) {
            return false;
        }
        if (lastStride < curStride) {
            isTranspose = true;
        }
        lastStride = curStride;
        strideIndexPairs.emplace_back(std::make_pair(curStride, std::make_pair(i, viewShape[i])));
    }
    if (!isTranspose) {
        return false;
    }
    // strides顺序排序
    std::sort(strideIndexPairs.rbegin(), strideIndexPairs.rend());
    if (!IsContiguousStride(strideIndexPairs)) {
        return false;
    }
    std::vector<int> indexs;
    for (auto it = strideIndexPairs.begin(); it != strideIndexPairs.end(); it++) {
        indexs.push_back(it->second.first);
    }
    // ACLNN已将需要交换末两维的场景归一化，tiling侧仅接收{1, 0, 2}
    const std::vector<int> transposeIndexs = {1, 0, 2};
    return indexs == transposeIndexs;
}

bool MatMulV3TilingHelper::IsContiguousStride(StrideIndexPairs& strideIndexPairs)
{
    int64_t expectStride = 1;
    for (auto it = strideIndexPairs.rbegin(); it != strideIndexPairs.rend(); it++) {
        if (it->first != expectStride) {
            return false;
        }
        expectStride *= it->second.second;
    }
    return true;
}

MatMulV3TilingHelper::SliceInfo MatMulV3TilingHelper::GetSliceInfo(const gert::TilingContext* context, uint32_t baseM,
                                                                   bool isATrans)
{
    auto selfViewShape = context->GetInputShape(0)->GetOriginShape();
    auto mat2Shape = context->GetInputShape(1)->GetOriginShape();
    auto selfStorageShape = context->GetInputShape(0)->GetStorageShape();
    auto selfViewStride = context->GetInputStride(0);
    const bool strideOverflow = IsSelfViewStrideOverflow(context);
    if (!strideOverflow && selfViewStride != nullptr && context->InputIsView(0) &&
        (selfViewShape.GetDimNum() == NUM_THREE || selfViewShape.GetDimNum() == NUM_TWO) &&
        mat2Shape.GetDimNum() == NUM_TWO && selfStorageShape.GetDimNum() == NUM_ONE) {
        if (selfViewShape.GetDimNum() == NUM_THREE) {
            return {static_cast<uint32_t>(selfViewShape[1]), static_cast<uint32_t>(selfViewStride->GetStride(0)),
                    static_cast<uint32_t>(selfViewStride->GetStride(1))};
        } else {
            return {1, static_cast<uint32_t>(selfViewStride->GetStride(0)),
                    static_cast<uint32_t>(selfViewStride->GetStride(0))};
        }
    }
    uint32_t rowStride = isATrans ? 1 : static_cast<uint32_t>(selfViewShape.GetDim(selfViewShape.GetDimNum() - 1));
    return {baseM, 1, rowStride};
}

void MatMulV3TilingHelper::GetRebalanceBlock(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                             MatMulV3RunInfo& runInfo, const gert::TilingContext* context)
{
    // 获取规格，计算相关性能指标
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGW(context->GetNodeName(), "platformInfo is null");
        return;
    }
    double hbmBW = GetHbmBW(static_cast<int64_t>(compileInfo.aicNum), compileInfo, platformInfo);
    double l2BW = GetL2BW(static_cast<int64_t>(compileInfo.aicNum), compileInfo, platformInfo);
    double singleCoreComputePower = GetCoreFreq(platformInfo) * NUM_EIGHT;
    bool isFP32 = args.aType == ge::DT_FLOAT && !args.isHf32;
    if (IsNpuArch3510Series(compileInfo.npuArch) && isFP32) {
        singleCoreComputePower /= BASIC_BLOCK_SIZE_16;
    }
    // balanceRateEdge用于判断是否取得最优解，进行减枝, 默认0.9
    double balanceRateEdge = 0.9;
    double computePower = singleCoreComputePower * compileInfo.aicNum;

    // 切K场景，要求输出size同时小于L0C和UB
    uint64_t baseMNBufferLimit = runInfo.usedCoreNum == compileInfo.aicNum ?
                                     compileInfo.l0CSize :
                                     std::min(compileInfo.l0CSize, compileInfo.ubSize * GetAivToAicRatio(compileInfo));

    uint64_t batchNum = IsMatMulTiling(args, compileInfo.npuArch) ? 1UL : args.batchInfo->batchA;
    runInfo.cubeBoundEdge = GetCubeBoundEdge(compileInfo, args, batchNum, hbmBW, l2BW, computePower);
    uint64_t baseMBest = std::min(ops::CeilAlign(args.mValue, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_256);
    uint64_t baseNBest = std::max(
        BASIC_BLOCK_SIZE_16,
        std::min(ops::CeilAlign(args.nValue, BASIC_BLOCK_SIZE_16),
                 ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32 / baseMBest, BASIC_BLOCK_SIZE_16)));
    double cubeBoundParamBest = (1.0 / baseMBest) + (1.0 / baseNBest);
    bool isMemoryBound = cubeBoundParamBest > runInfo.cubeBoundEdge;
    uint64_t innerAlignUnit = isMemoryBound ? BASIC_BLOCK_SIZE_128 : BASIC_BLOCK_SIZE_64;

    // fixpipe bound场景下，要求baseN是256B对齐，发挥搬出带宽
    double fixpBoundEdge = GetFixpipeBoundEdge(args, hbmBW, l2BW);
    uint64_t baseMAlignUnit = args.isATrans ? innerAlignUnit / args.aDtypeSize : BASIC_BLOCK_SIZE_16;
    uint64_t baseNAlignUnit = (static_cast<double>(args.kValue) < fixpBoundEdge) ?
                                  (BASIC_BLOCK_K_256_BYTE / args.bDtypeSize) :
                                  (args.isBTrans ? BASIC_BLOCK_SIZE_16 : innerAlignUnit / args.bDtypeSize);

    // 计算候选解集的上界
    uint64_t maxBaseM = GetMaxBaseWithLimit(compileInfo, args, baseMNBufferLimit, baseMAlignUnit, false, isMemoryBound);
    uint64_t maxBaseN = GetMaxBaseWithLimit(compileInfo, args, baseMNBufferLimit, baseNAlignUnit, true, isMemoryBound);

    runInfo.baseM = std::max(BASIC_BLOCK_SIZE_16, std::min(maxBaseM, BASIC_BLOCK_SIZE_256));
    runInfo.baseN = std::max(
        BASIC_BLOCK_SIZE_16,
        std::min(maxBaseN, ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32 / runInfo.baseM, baseNAlignUnit)));
    runInfo.cubeBoundParam = (1.0 / runInfo.baseM) + (1.0 / runInfo.baseN);
    runInfo.cubeBoundEdge = runInfo.cubeBoundEdge * MatMulV3TilingHelper::GetCubeBoundRatio(compileInfo);
    double balanceRate = GetBalanceRateWithTail(args, compileInfo.npuArch, runInfo.usedCoreNum, runInfo.baseM,
                                                runInfo.baseN);
    uint64_t round = batchNum * MathUtil::CeilDivision(args.mValue, runInfo.baseM) *
                     MathUtil::CeilDivision(args.nValue, runInfo.baseN);
    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1 && curBaseM <= maxBaseM; curBaseM -= baseMAlignUnit) {
        uint64_t curMaxBaseN = std::min(maxBaseN,
                                        ops::FloorAlign(baseMNBufferLimit / DATA_SIZE_FP32 / curBaseM, baseNAlignUnit));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1 && curBaseN <= curMaxBaseN; curBaseN -= baseNAlignUnit) {
            double curCubeBoundParam = (1.0 / curBaseM) + (1.0 / curBaseN);
            double curBalanceRate = GetBalanceRateWithTail(args, compileInfo.npuArch, runInfo.usedCoreNum, curBaseM,
                                                           curBaseN);
            // 当前最优解满足负载均衡阈值时，本轮解集无法在计算访存拿到收益时过滤本轮解集
            bool skipCond = balanceRate >= balanceRateEdge && curCubeBoundParam > runInfo.cubeBoundParam &&
                            curCubeBoundParam > runInfo.cubeBoundEdge && runInfo.cubeBoundEdge > 0 &&
                            round >= runInfo.usedCoreNum;
            bool fp32SkipCond = false;
            if (isFP32 && curCubeBoundParam < runInfo.cubeBoundEdge) {
                if (compileInfo.npuArch == Ops::Base::DAV_9201 || compileInfo.npuArch == Ops::Base::DAV_9202) {
                    // 9201/9202：小shape场景baseM/baseN下限取min(64, m/n)，避免误剪
                    fp32SkipCond = curBaseM < std::min(FP32_MIN_BASE_BLOCK, args.mValue) ||
                                   curBaseN < std::min(FP32_MIN_BASE_BLOCK, args.nValue);
                } else {
                    // 3510：FP32 cubeBound场景且mCnt*nCnt大于核数时，baseM/baseN需大于64
                    uint64_t usedCoreTmp = MathUtil::CeilDivision(args.mValue, curBaseM) *
                                           MathUtil::CeilDivision(args.nValue, curBaseN);
                    fp32SkipCond = ((curBaseM < FP32_MIN_BASE_BLOCK && args.mValue > curBaseM) ||
                                    (curBaseN < FP32_MIN_BASE_BLOCK && args.nValue > curBaseN)) &&
                                   usedCoreTmp > compileInfo.aicNum;
                }
            }
            skipCond = skipCond || fp32SkipCond;
            if (skipCond) {
                continue;
            }
            // 当前解满足cubebound并且负载均衡率更高
            bool cubeBoundCond = curCubeBoundParam <= runInfo.cubeBoundEdge && curBalanceRate > balanceRate;
            // 综合评选负载均衡和计算访存能力
            bool balanceCond = ((curCubeBoundParam / curBalanceRate) < (runInfo.cubeBoundParam / balanceRate)) ||
                               ((std::abs(curCubeBoundParam / curBalanceRate - runInfo.cubeBoundParam / balanceRate) <
                                 EPSILON) &&
                                curBalanceRate > balanceRate);
            bool updateCond = cubeBoundCond || balanceCond;
            if (updateCond) {
                if (cubeBoundCond) {
                    runInfo.cubeBoundEdge = curCubeBoundParam;
                }
                runInfo.baseM = curBaseM;
                runInfo.baseN = curBaseN;
                runInfo.cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
                round = batchNum * MathUtil::CeilDivision(args.mValue, runInfo.baseM) *
                        MathUtil::CeilDivision(args.nValue, runInfo.baseN);
            }
        }
    }
    runInfo.baseM = std::min(ops::CeilAlign(args.mValue, BASIC_BLOCK_SIZE_16), runInfo.baseM);
    runInfo.baseN = std::min(ops::CeilAlign(args.nValue, BASIC_BLOCK_SIZE_16), runInfo.baseN);
    GetBaseK(compileInfo, args, runInfo);
    uint64_t mCore = MathUtil::CeilDivision(args.mValue, runInfo.baseM);
    uint64_t nCore = MathUtil::CeilDivision(args.nValue, runInfo.baseN);
    runInfo.usedCoreNum = std::min(batchNum * mCore * nCore, runInfo.usedCoreNum);
    runInfo.dbL0C = runInfo.baseM * runInfo.baseN * DATA_SIZE_FP32 * DB_SIZE <= compileInfo.l0CSize ? DB_SIZE : 1UL;
    runInfo.mixInfo.ubDB = MatMulV3TilingHelper::CalcUbDB(compileInfo, runInfo.baseM, runInfo.baseN);
}

double MatMulV3TilingHelper::GetHbmBW(int64_t usedCoreNum, const MatmulV3CompileInfo& compileInfo,
                                      fe::PlatFormInfos* platformInfo)
{
    std::string coreCntStr = "32";
    std::string ddrRateStr = "31";
    platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    // 32:default coreCntStr; 31:default ddrRateStr;
    double totalHbmBandwidth = GetCoreFreq(platformInfo) * StrToIntWithDefault(coreCntStr, 32) *
                               StrToIntWithDefault(ddrRateStr, 31) / KB_SIZE;
    uint64_t bwSaturationCoreNum = static_cast<uint64_t>(compileInfo.aicNum);
    if (compileInfo.npuArch == Ops::Base::DAV_9202) {
        // 9202的HBM带宽较小，使用核数达到总核数一半时就会把带宽打满，因此需要做出限制，HBM性能在前半段线性，后半段逼近峰值
        bwSaturationCoreNum /= 2;
    }
    return std::min(totalHbmBandwidth, totalHbmBandwidth * (static_cast<double>(usedCoreNum) / bwSaturationCoreNum));
}

double MatMulV3TilingHelper::GetL2BW(int64_t usedCoreNum, const MatmulV3CompileInfo& compileInfo,
                                     fe::PlatFormInfos* platformInfo)
{
    std::string coreCntStr = "32";
    std::string l2RateStr = "100";
    platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    platformInfo->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    // 32:default coreCntStr; 100:default coreCntStr;
    double totalL2Bandwidth = GetCoreFreq(platformInfo) * StrToIntWithDefault(coreCntStr, 32) *
                              StrToIntWithDefault(l2RateStr, 100) / KB_SIZE;
    return totalL2Bandwidth * (static_cast<double>(usedCoreNum) / compileInfo.aicNum);
}

double MatMulV3TilingHelper::GetCoreFreq(fe::PlatFormInfos* platformInfo)
{
    std::string freqStr = "1650";
    platformInfo->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);
    // 1650:default freqStr;
    return StrToIntWithDefault(freqStr, 1650) / static_cast<double>(THOUSAND_NUM);
}
} // namespace matmul_v3_advanced
} // namespace optiling
