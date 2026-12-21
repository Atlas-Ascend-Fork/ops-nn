/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_streamk.h
 * \brief 小shape通用核间切K模板串联类：小shape模板（conv_bp_small_shape.h，N=2运行期切分、
 *        fp16/bf16）的泛化版本，小shape模板load/compute/store零改动——装载/计算/汇出走本模板专用
 *        的streamk模块（含fp32 b32分形口径），切K分核按N=CalStreamkCoreNum泛化：
 *        N<=2块尾fixpipe随路atomic累加（与小shape模板一致），N>=3各核落盘workspace本核slot、
 *        AIV按固定slot顺序归约出y（确定性，见store/reduce模块）。
 *        hf32：Init按cfg.hf32Flag对称开关SetHF32Mode（End无条件关闭防污染），
 *        fp32输入（含hf32）由host仅在本模板（coreStreamK>2）准入下发。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_H
#define CONV_BP_SMALL_SHAPE_STREAMK_H

#include "conv_bp_small_shape_streamk_config.h"
#include "conv_bp_small_shape_streamk_load.h"
#include "conv_bp_small_shape_streamk_compute.h"
#include "conv_bp_small_shape_streamk_store.h"
#include "conv_bp_small_shape_streamk_reduce.h"

namespace BpSmallShape {

// 小shape通用核间切K串联类（host复用DoStreamKTiling结果准入：streamkType=BATCHDOUT/HWOUT，
// 有效分核数N=CalStreamkCoreNum>=2，blockDim=usedCoreNum=N*totalCnt）。N个cube核
// （block_idx/N为共享基本块、block_idx%N为切分轴核序号kCoreIdx）按tiling的BATCHDOUT/HWOUT策略
// 各算同一tile的一部分（BATCHDOUT：核j算bd段[j*singleCoreBatchDout, +len)，K(howo)全量；
// HWOUT：核j算K段[j*singleCoreK, +len)，wo对齐，batchDout全量）。
// 块尾汇出：N<=2直接fixpipe到同一y区域随路(atomic)累加（依赖入口清零，与小shape模板一致）；
// N>=3各核fixpipe到workspace本核slot（无atomic），AIV按固定slot顺序归约出y（逐位确定，
// 见ReduceOut）——无跨核flag屏障以外的核间同步
template <typename SrcT>
class ConvBackpropFilterSmallShapeStreamK {
public:
    __aicore__ inline void Init(const SmallShapeStreamkConfig& cfg, GM_ADDR fmap, GM_ADDR dy, GM_ADDR y, GM_ADDR ws)
    {
        ctx_.fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(fmap));
        ctx_.dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(dy));
        ctx_.yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        if (ws != nullptr) {
            ctx_.wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        }
        // hf32按tiling开关（flag=0时显式关闭，防同核前序kernel残留开启污染本核fp32 Mmad；
        // 舍入取nearest-even，与通用/DLoad路径同口径；End对称关闭）。
        // 必须读cfg而非ctx_：ctx_.hf32Flag要等下方DeriveBlock→DeriveCommon才装载，先读ctx_恒为
        // 初始值0，hf32全程关闭，fp32 Mmad将退化为非hf32慢速路径
        SetHF32Mode(cfg.hf32Flag != 0);
        SetHF32TransMode(0);
        DeriveBlock(cfg);
        // 释放向预置（End对称消费）：各在用L1集/L0半区初始可写（未用者不预置不消费）
        SetFlag<HardEvent::MTE1_MTE2>(0);
        if (l1Db_ > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(1);
        }
        SetFlag<HardEvent::M_MTE1>(0);
        if (l0Db_ > 1) {
            SetFlag<HardEvent::M_MTE1>(1);
        }
    }

    // AIV入口（仅N>=SS_DET_WS_CORE_MIN时由wrapper调用）：
    // 纯量派生+y/ws绑定——无L1/L0视图与AIC事件预置（AIV不触碰Cube事件对）
    __aicore__ inline void InitAiv(const SmallShapeStreamkConfig& cfg, GM_ADDR y, GM_ADDR ws)
    {
        ctx_.yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        ctx_.wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        DeriveCommon(cfg);
    }

    // AIV确定性归约入口（wrapper在AIV侧调用，见ReduceOut）
    __aicore__ inline void ReduceProcess() { ReduceOut<SrcT>(ctx_); }

    __aicore__ inline void Process()
    {
        // blockDim=N*totalCnt（切K）<= coreNum=硬件核数；防御保留
        if (block_idx >= ctx_.cfg.coreNum) {
            return;
        }
        const bool isWsOut = ctx_.kSplitCoreNum >= SS_DET_WS_CORE_MIN;
        // 切K退化场景（本核K段或bd段为0，如BATCHDOUT/HWOUT尾核截断）：无计算无落盘。
        // ws模式下仍须参与跨核flag纪律（flag4全AIC栅栏+flag8通知），防AIV侧Wait悬空
        if (ctx_.kLenTotal == 0 || ctx_.bdLenTotal == 0) {
            NotifyReduceDone();
            return;
        }
        bool isFirstMmad = true;
        uint32_t l1Seq = 0; // L1集游标：批粒度递增，保证集严格交替
        uint32_t l0Seq = 0; // L0半区游标：子块粒度递增，保证半区严格交替
        const uint32_t kEnd = ctx_.kOffset + ctx_.kLenTotal; // 本核K区间终点（不切时=howo）
        // 批级标量外提（每批/每轮不变项，消除逐批重复派生）：resMis=驻留批长是否wo对齐；
        // dyOff0/fmapOff0为本核m/n/dk块在dedy/fmap上的固定偏移（逐轮仅bIdx/oIdx分量变化）
        const uint32_t resMis = ctx_.residencyK % ctx_.cfg.wo;
        const uint64_t dyOff0 = static_cast<uint64_t>(mIdx_) * ctx_.cfg.baseM * ctx_.dhwO;
        const uint64_t fmapOff0 = static_cast<uint64_t>(nIdx_) * ciBase_ * ctx_.dhwI +
                                  static_cast<uint64_t>(dkIdx_) * ctx_.hwI;
        for (uint32_t bd = ctx_.bdStart; bd < ctx_.bdStart + ctx_.bdLenTotal; bd++) {
            const uint32_t bIdx = bd / ctx_.cfg.dout;
            const uint32_t oIdx = bd - bIdx * ctx_.cfg.dout;
            // 本轮A/B源基址：dedy[batch][cout段][dout]、fmap[batch][cin段][din=oIdx+dkIdx]
            // （D向pad=0/stride=1准入下 dinIdx=oIdx+dkIdx∈[0,di) 恒有效，无须有效性判断）
            const uint64_t dyRound = static_cast<uint64_t>(bIdx) * ctx_.cfg.cout * ctx_.dhwO + dyOff0 +
                                     oIdx * ctx_.howo;
            const uint64_t fmapRound = static_cast<uint64_t>(bIdx) * ctx_.cfg.cin * ctx_.dhwI + fmapOff0 +
                                       oIdx * ctx_.hwI;
            // 驻留批循环：每批一次GM→L1装载（min(stepKa,stepKb)个baseK分块），尾批收缩；
            // 切K(HWOUT)时批首从kOffset起、批界收敛到本核K区间终点（kOffset为wo对齐）。
            // 角落场景（residencyK非wo对齐，即sK*baseK<LCM(wo,16)且wo∤sK*baseK）：
            // 仅漂移批（bStart非行首）钳位到当前行尾——批覆盖行数恒1，B侧L1预算恒安全
            // （1≤GetHiCal下界hoCal）；行首对齐批放行全长（行数≤ceil(residencyK/wo)≤hoCal，
            // bRows公式已覆盖），批序列在[全长批,行尾批]间交替，MTE2命令数仅为简单全钳位的~1/2
            for (uint32_t bStart = ctx_.kOffset; bStart < kEnd;) {
                uint32_t bKLen = BatchKLen(ctx_.residencyK, bStart, kEnd);
                ctx_.bStartW = bStart % ctx_.cfg.wo;
                if (resMis != 0 && ctx_.bStartW != 0) {
                    const uint32_t rowTail = ctx_.cfg.wo - ctx_.bStartW;
                    bKLen = (bKLen < rowTail) ? bKLen : rowTail;
                }
                // 批级派生一次（LoadInStreamK/MmadComputeStreamK经ctx共享，替代原模块内各算一遍）：
                // B侧窗口参数bh + load3d批级字段（l1H/顶部钳位）+ load2d/A1批Kpad步长
                ctx_.srcHo = bStart / ctx_.cfg.wo;
                ctx_.hoRows = (ctx_.bStartW + bKLen - 1) / ctx_.cfg.wo + 1;
                ctx_.bh = CalBHWindow(ctx_.cfg, ctx_.srcHo, ctx_.hoRows);
                ctx_.load2d.srcStride = CeilDivU64(bKLen, SS_C0); // 源内K行距=批Kpad/16
                ctx_.load3d.l1H = static_cast<uint16_t>(ctx_.bh.loadRows);
                ctx_.load3d.padList[2] = static_cast<uint8_t>(ctx_.bh.padUpClamp);
                const uint32_t nChunk = CeilDivU64(bKLen, ctx_.cfg.baseK);
                const uint32_t l1Set = l1Seq & l1DbMask_;
                l1Seq++;
                BindL1Set(l1Set);
                WaitFlag<HardEvent::MTE1_MTE2>(l1Set); // 集空闲（双缓冲时等2批前MTE1读毕）
                LoadInStreamK<SrcT>(ctx_, dyRound, fmapRound, bStart, bKLen);
                SetFlag<HardEvent::MTE2_MTE1>(l1Set);
                WaitFlag<HardEvent::MTE2_MTE1>(l1Set); // 批数据就绪（整批一次）

                // 批内子块循环：L1→L0装载+Mmad逐子块，L0半区子块级乒乓
                for (uint32_t j = 0; j < nChunk; j++) {
                    const uint32_t l0pp = l0Seq & l0DbMask_;
                    l0Seq++;
                    BindL0Half(l0pp);
                    WaitFlag<HardEvent::M_MTE1>(l0pp); // 半区空闲（等2子块前Mmad完成）
                    MmadComputeStreamK<SrcT>(ctx_, bStart, bKLen, j, nChunk, l0pp, l1Set, isFirstMmad);
                }
                bStart += bKLen;
            }
        }

        // 块尾单次搬出（M_FIX保证末个Mmad落L0C后才fixpipe；D向无跳过逻辑下，
        // 通过kLenTotal/bdLenTotal守卫即必有至少一次Mmad，L0C恒已初始化）
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        if (isWsOut) {
            // N>=3确定性路径：L0C部分和紧凑落盘本核slot，flag4全AIC栅栏+flag8通知AIV归约
            StoreOutWs<SrcT>(ctx_);
            NotifyReduceDone();
        } else {
            // N<=2：atomic直出（N=2两加数可交换/N=1单写，逐位确定），依赖入口清零
            StoreOutStreamK<SrcT>(ctx_);
        }
    }

    __aicore__ inline void End()
    {
        // hf32对称关闭（无条件——含flag=0路径，防残留开启污染同核后续kernel，同DLoad口径）
        SetHF32Mode(false);
        // 消费残留Set：末轮各在用集/半区释放 + 未用者Init预置，防污染同核后续kernel
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        if (l1Db_ > 1) {
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        if (l0Db_ > 1) {
            WaitFlag<HardEvent::M_MTE1>(1);
        }
    }

private:
    // AIC落盘完成通知（ws模式）：flag4全AIC栅栏（PIPE_FIX保证Set晚于本核fixpipe完成，
    // 全部AIC过栅栏即全部slot就绪）→ flag8 MODE2定向通知AIV；非ws模式空操作
    __aicore__ inline void NotifyReduceDone()
    {
        if (ctx_.kSplitCoreNum >= SS_DET_WS_CORE_MIN) {
            CrossCoreSetFlag<SS_DET_SYNC_MODE0, PIPE_FIX>(SS_DET_AIC_BARRIER_FLAG);
            CrossCoreWaitFlag(SS_DET_AIC_BARRIER_FLAG);
            CrossCoreSetFlag<SS_DET_SYNC_MODE2, PIPE_FIX>(SS_DET_AIC_NOTIFY_FLAG);
        }
    }

    __aicore__ inline void DeriveBlock(const SmallShapeStreamkConfig& cfg)
    {
        DeriveCommon(cfg);
        InitBuffer();
    }

    // 纯量派生（AIC/AIV共用）：量纲/切K分核与段界/基本块索引/y基址
    __aicore__ inline void DeriveCommon(const SmallShapeStreamkConfig& cfg)
    {
        ctx_.cfg = cfg;
        InitCtx();
        DeriveRange();
        DeriveBlockShape();
    }

    __aicore__ inline void InitCtx()
    {
        ctx_.hwK = ctx_.cfg.hk * ctx_.cfg.wk;
        ctx_.dhwK = ctx_.cfg.dk * ctx_.hwK;
        ctx_.howo = ctx_.cfg.ho * ctx_.cfg.wo;
        ctx_.dhwO = ctx_.cfg.dout * ctx_.howo;
        ctx_.dhwI = ctx_.cfg.di * ctx_.cfg.hi * ctx_.cfg.wi;
        ctx_.hwI = ctx_.cfg.hi * ctx_.cfg.wi;
        // 驻留批K长上界：min(stepKa,stepKb)块×baseK（A/B同批装载同批消费取min；
        // sK<=min(stepKa,stepKb)保证批足迹≤AL1/BL1预算），clamp至[baseK, min(SS_BATCH_K_MAX,howo)]
        // （uint16防御；howo<批长上界时收敛为howo单批，足迹不超过实批）
        uint32_t sK = (ctx_.cfg.stepKa < ctx_.cfg.stepKb) ? ctx_.cfg.stepKa : ctx_.cfg.stepKb;
        sK = (sK < 1) ? 1 : sK;
        uint32_t residencyK = sK * ctx_.cfg.baseK;
        // LCM(wo,16)向下钳位（sK*baseK>=LCM时）：批首恒wo对齐（消除walk/patch漂移项）且16对齐
        // （A侧布局证明aMax=mLen16×Ceil(residencyK,16)*16无pad、≤stepKa*baseK*baseM=AL1预算；
        // wo倍数但非16倍数将引入pad越预算）；钳位只缩小批足迹，L1/L0校验结论自动保持。
        // sK*baseK<LCM时保持原值（角落场景，批循环内按行尾钳位）
        uint32_t gcdWo16 = SS_C0;
        while (ctx_.cfg.wo % gcdWo16 != 0) {
            gcdWo16 >>= 1;
        }
        const uint32_t lcmWo16 = ctx_.cfg.wo / gcdWo16 * SS_C0;
        if (residencyK >= lcmWo16) {
            residencyK = residencyK / lcmWo16 * lcmWo16;
        }
        const uint32_t residencyCap = (ctx_.howo < SS_BATCH_K_MAX) ? ctx_.howo : SS_BATCH_K_MAX;
        residencyK = (residencyK > residencyCap) ? residencyCap : residencyK;
        ctx_.residencyK = residencyK;
    }

    // 本核的K区间与batch*dout区间：按有效分核数N切分（host的DoStreamkBy*已将coreStreamK收敛为N，
    // blockDim=N*totalCnt，block_idx=N*blockIdx+kCoreIdx），核序号kCoreIdx=block_idx%N
    __aicore__ inline void DeriveRange()
    {
        const SmallShapeConfig& cfg = ctx_.cfg;
        const uint32_t batchDout = cfg.batch * cfg.dout;
        ctx_.kOffset = 0;
        ctx_.kLenTotal = ctx_.howo;
        ctx_.bdStart = 0;
        ctx_.bdLenTotal = batchDout;
        ctx_.kSplitCoreNum = CalStreamkCoreNum(cfg.streamkType, cfg.batch, cfg.dout, cfg.ho, cfg.wo,
                                               cfg.singleCoreBatchDout, cfg.singleCoreK);
        const uint32_t coreIdx = block_idx % ctx_.kSplitCoreNum;
        if (cfg.streamkType == SS_STREAMK_HWOUT) {
            // HWout：核j算K段[j*singleCoreK, +singleCoreK)（wo对齐），尾核截断到howo；bd全量
            const uint64_t kOff = static_cast<uint64_t>(coreIdx) * cfg.singleCoreK;
            ctx_.kOffset = static_cast<uint32_t>(kOff);
            uint64_t kLen = 0;
            if (ctx_.howo > kOff) {
                kLen = ctx_.howo - kOff;
                kLen = (kLen < cfg.singleCoreK) ? kLen : cfg.singleCoreK;
            }
            ctx_.kLenTotal = static_cast<uint32_t>(kLen);
        } else { // SS_STREAMK_BATCHDOUT
            // BatchDout：核j算bd段[j*singleCoreBatchDout, +singleCoreBatchDout)，尾核截断到bd；
            // K(howo)全量
            const uint64_t bdStart = static_cast<uint64_t>(coreIdx) * cfg.singleCoreBatchDout;
            ctx_.bdStart = static_cast<uint32_t>(bdStart);
            uint64_t bdLen = 0;
            if (batchDout > bdStart) {
                bdLen = batchDout - bdStart;
                bdLen = (bdLen < cfg.singleCoreBatchDout) ? bdLen : cfg.singleCoreBatchDout;
            }
            ctx_.bdLenTotal = static_cast<uint32_t>(bdLen);
        }
    }

    // 本核基本块索引与段长（尾核取尾值；baseN为hk*wk*16整倍保证nLen恒为hwK整倍）；
    // 切K时N核共享一个基本块（block_idx/N），切分轴核序号=block_idx%N（见上方kCoreIdx派生）
    __aicore__ inline void DeriveBlockShape()
    {
        const SmallShapeConfig& cfg = ctx_.cfg;
        const uint64_t nTotal = static_cast<uint64_t>(cfg.cin) * ctx_.hwK;
        const uint32_t nCnt = CeilDivU64(nTotal, cfg.baseN);
        const uint32_t mCnt = CeilDivU64(cfg.cout, cfg.baseM);
        const uint64_t blockIdx = block_idx / ctx_.kSplitCoreNum;
        dkIdx_ = static_cast<uint32_t>(blockIdx % cfg.dk);
        nIdx_ = static_cast<uint32_t>((blockIdx / cfg.dk) % nCnt);
        mIdx_ = static_cast<uint32_t>(blockIdx / (static_cast<uint64_t>(nCnt) * cfg.dk));
        ctx_.mLen = (mIdx_ == mCnt - 1) ? (cfg.cout - (mCnt - 1) * cfg.baseM) : cfg.baseM;
        ctx_.nLen = static_cast<uint32_t>((nIdx_ == nCnt - 1) ? (nTotal - (nCnt - 1) * cfg.baseN) : cfg.baseN);
        ctx_.ciSlice = ctx_.nLen / ctx_.hwK;
        ciBase_ = cfg.baseN / ctx_.hwK; // cin均匀核间步长（=singleCoreCin）
        // y NCDHW块基址：[co][ci][dk][hk][wk]
        ctx_.yBase = (static_cast<uint64_t>(mIdx_) * cfg.baseM * cfg.cin + static_cast<uint64_t>(nIdx_) * ciBase_) *
                         ctx_.dhwK +
                     static_cast<uint64_t>(dkIdx_) * ctx_.hwK;
    }

    // AIC专属派生（Init调用）：L1/L0足迹与绑定 + L0C视图 + shape级标量缓存
    __aicore__ inline void InitBuffer()
    {
        const SmallShapeConfig& cfg = ctx_.cfg;
        // L1缓冲集布局：集s=B区[s*setStride, +bMax)+A区[+bMax, +aMax)。按驻留批上界取足迹
        // （批足迹=Ceil(mLen,16)*16×Ceil(residencyK,16)*16 / 批窗口行×wi×ci16，sK<=min(stepKa,stepKb)
        // 下≤tiling的AL1/BL1预算，min深度下集足迹恒不超界；实际批bKLen≤residencyK，集布局恒定）
        aMaxBytes_ = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0 * CeilDivU64(ctx_.residencyK, SS_C0) * SS_C0 *
                     static_cast<uint32_t>(sizeof(SrcT));
        // B侧H向输入行跨度按strideH折算（与host GetHiCal预算公式一致，L1足迹受tiling stride感知校验约束）：
        // 批最大输出行数=Ceil(residencyK,wo)，行跨度=(行数-1)*strideH+hk（钳位装载只减不增）
        const uint32_t bRowsMax = CeilDivU64(ctx_.residencyK, cfg.wo);
        const uint32_t bRows = (bRowsMax - 1) * cfg.strideH + cfg.hk;
        bMaxBytes_ = bRows * cfg.wi * CeilDivU64(ctx_.ciSlice, SS_C0) * SS_C0 * static_cast<uint32_t>(sizeof(SrcT));
        l1Db_ = ClampDb(cfg.al1Pbuffer, cfg.bl1Pbuffer);
        l0Db_ = ClampDb(cfg.al0Pbuffer, cfg.bl0Pbuffer);
        l1DbMask_ = l1Db_ - 1;
        l0DbMask_ = l0Db_ - 1;
        setStride_ = bMaxBytes_ + aMaxBytes_;
        BindL1Set(0);
        BindL0Half(0);
        // L0C单视图按cl0Pbuffer分半（单子块全量累加无乒乓对象；块足迹≤L0C/cl0Pbuffer由dbL0C约束保证）
        const uint32_t cl0Db = (cfg.cl0Pbuffer > 1) ? SS_MAX_DB : SS_MIN_DB;
        ctx_.l0c = LocalTensor<float>(TPosition::CO1, 0, TOTAL_L0C_SIZE / cl0Db / sizeof(float));

        // shape级标量缓存（见SmallShapeStreamkCtx字段注释）：DeriveBlock一次初始化，模块内仅patch
        // 逐批/逐子块变化字段，消除每批CalBHWindow×2、每子块参数结构体重建与重复Ceil除法
        ctx_.mLen16 = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0;
        ctx_.ciSlice16 = CeilDivU64(ctx_.ciSlice, SS_C0) * SS_C0;
        ctx_.nExt = ctx_.ciSlice16 * ctx_.hwK;
        ctx_.mmadM = (ctx_.mLen == 1) ? SS_C0 : ctx_.mLen;
        ctx_.smallMmad = (static_cast<uint64_t>(ctx_.mmadM) * ctx_.nExt < SS_MMAD_BARRIER_THRESHOLD) ? 1U : 0U;
        ctx_.load2d = {};
        ctx_.load2d.mStartPosition = 0;
        ctx_.load2d.kStartPosition = 0;
        // 转置load2d计量：mStep=K轴16元素单位（dtype无关，A1行按16填充即为此）、kStep=M轴32B单位
        // （b16:16元素/组=b16的C0组、b32:8元素/组=b32的C0组，b32恒偶满足kStep约束）、
        // src/dstStride=512B分形单位（b16与b32每k分形均=mLen16*32B，公式dtype无关）
        ctx_.load2d.kStep = ctx_.mLen16 / C0Of<SrcT>(); // M的32B组数（fp16: m0组数）
        ctx_.load2d.dstStride = ctx_.mLen16 / SS_C0;    // dst侧k分形步进（L0A每k块=mLen16*32B）
        ctx_.load2d.ifTranspose = 1;
        ctx_.load3d = {};
        ctx_.load3d.l1W = static_cast<uint16_t>(cfg.wi);
        ctx_.load3d.padList[0] = static_cast<uint8_t>(cfg.padL);
        ctx_.load3d.padList[1] = static_cast<uint8_t>(cfg.padR);
        ctx_.load3d.padList[3] = SS_PAD_BOTTOM_COMPAT;
        // channelSize=通道视图范围（元素）：nLen/hwK=ciSlice按16填充=ciSlice16（b32满足N*8约束）
        ctx_.load3d.channelSize = CeilDivU64(ctx_.nLen, ctx_.hwK * SS_C0) * SS_C0;
        if constexpr (IsFp32<SrcT>()) {
            // b32：load3d通道分形c0=8，L0B n0=16分形须由repeat按(2g,2g+1)配对拼装，单命令kExtension
            // 只取单tap窗（多tap的k轴序与L0C块序不兼容，逐tap命令见MmadComputeStreamK；dload模板同源）
            ctx_.load3d.kExtension = C0Of<SrcT>();
        } else {
            ctx_.load3d.kExtension = ctx_.nExt; // N轴结构范围（3510约束）
        }
        ctx_.load3d.kStartPt = 0;
        ctx_.load3d.strideW = static_cast<uint8_t>(cfg.strideW);
        ctx_.load3d.strideH = static_cast<uint8_t>(cfg.strideH);
        ctx_.load3d.filterW = static_cast<uint8_t>(cfg.wk);
        ctx_.load3d.filterH = static_cast<uint8_t>(cfg.hk);
        ctx_.load3d.dilationFilterW = 1;
        ctx_.load3d.dilationFilterH = 1;
        ctx_.load3d.filterSizeW = false;
        ctx_.load3d.filterSizeH = false;
        ctx_.load3d.enTranspose = false;
        ctx_.load3d.fMatrixCtrl = false;
        if constexpr (IsFp32<SrcT>()) {
            // b32逐tap装载repeat（mode=1沿width/N向）：repeatStride=hwK（src步进，dload din*hkwk的
            // din=1特例）、repeatTime=ciSlice16/8走满通道视图、dstStride=L0B每k块步进（nExt/16，
            // b32每k块=nExt*8元素=nExt*32B，公式与b16同形）；b16为repeatTime=1的哑配置
            ctx_.load3dRepeat = {static_cast<uint16_t>(ctx_.hwK), static_cast<uint8_t>(ctx_.ciSlice16 / C0Of<SrcT>()),
                                 1, static_cast<uint16_t>(CeilDivU64(ctx_.nExt, SS_C0))};
        } else {
            ctx_.load3dRepeat = {0, 1, 0, static_cast<uint16_t>(CeilDivU64(ctx_.nExt, SS_C0))};
        }
        ctx_.mmad = {};
        ctx_.mmad.m = ctx_.mmadM;
        ctx_.mmad.n = ctx_.nExt;
        ctx_.mmad.unitFlag = 0;
        ctx_.mmad.kDirectionAlign = 0;
        ctx_.mmad.cmatrixSource = 0;
        ctx_.aNz = {};
        ctx_.aNz.dnNum = 1;
        ctx_.aNz.dValue = ctx_.mLen;
        ctx_.aNz.srcDValue = ctx_.dhwO;
        ctx_.aNz.dstNzNStride = 1;
        ctx_.aNz.dstNzMatrixStride = 1;
        ctx_.bNz = {};
        ctx_.bNz.dnNum = 1;
        ctx_.bNz.dValue = ctx_.ciSlice;
        ctx_.bNz.srcDValue = ctx_.dhwI;
        ctx_.bNz.srcDnMatrixStride = ctx_.hwI;
        ctx_.bNz.dstNzNStride = 1;
    }

    // A/B同批装载同批消费，缓冲深度取两者pbuffer的min并收敛到[1,2]
    static __aicore__ inline uint32_t ClampDb(uint32_t dbA, uint32_t dbB)
    {
        uint32_t db = (dbA < dbB) ? dbA : dbB;
        return (db < 1) ? 1 : ((db > SS_MAX_DB) ? SS_MAX_DB : db);
    }

    __aicore__ inline void BindL1Set(uint32_t set)
    {
        const uint32_t base = set * setStride_;
        ctx_.l1b = LocalTensor<SrcT>(TPosition::A1, base, bMaxBytes_ / sizeof(SrcT));
        ctx_.l1a = LocalTensor<SrcT>(TPosition::A1, base + bMaxBytes_, aMaxBytes_ / sizeof(SrcT));
    }

    __aicore__ inline void BindL0Half(uint32_t half)
    {
        const uint32_t l0aBytes = TOTAL_L0A_SIZE / l0Db_;
        const uint32_t l0bBytes = TOTAL_L0B_SIZE / l0Db_;
        ctx_.l0a = LocalTensor<SrcT>(TPosition::A2, half * l0aBytes, l0aBytes / sizeof(SrcT));
        ctx_.l0b = LocalTensor<SrcT>(TPosition::B2, half * l0bBytes, l0bBytes / sizeof(SrcT));
    }

    SmallShapeStreamkCtx<SrcT> ctx_ = {};
    uint32_t mIdx_ = 0;
    uint32_t nIdx_ = 0;
    uint32_t dkIdx_ = 0;
    uint32_t ciBase_ = 1;
    uint32_t l1Db_ = 1; // L1缓冲集深度（min(al1Pbuffer,bl1Pbuffer)）
    uint32_t l0Db_ = 1; // L0A/L0B半区深度（min(al0Pbuffer,bl0Pbuffer)）
    uint32_t l1DbMask_ = 0;
    uint32_t l0DbMask_ = 0;
    uint32_t aMaxBytes_ = 0;
    uint32_t bMaxBytes_ = 0;
    uint32_t setStride_ = 0;
};

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STREAMK_H
