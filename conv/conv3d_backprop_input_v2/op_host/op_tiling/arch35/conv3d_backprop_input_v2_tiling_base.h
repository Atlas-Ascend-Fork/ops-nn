/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_tiling_base.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_TILING_BASE_H
#define CONV3D_BACKPROP_INPUT_V2_TILING_BASE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>
#include "op_host/tiling_base.h"
#include "conv/common/op_host/op_tiling/conv3d_op_type_v2.h"
#include "conv3d_backprop_input_v2_common.h"
#include "../common/conv_backprop_input_tuning_tiling.h"
#include "../common/conv_backprop_input_context_utils.h"
#include "../conv3d_backprop_input_v2_tiling_data_arch35.h"

namespace Ops {
namespace NN {
namespace Conv {
using namespace optiling;
using namespace Ops::NN::Optiling;

constexpr uint8_t TILING_GROUP_MODE_ORIGIN = 0;
constexpr uint8_t TILING_GROUP_MODE_ENLARGE = 1;
constexpr int64_t WORKSIZE = 16777216;
const int32_t PAD_DIM_LOW = 0;
const int32_t PAD_DIM_UP = 255;
constexpr uint32_t DB_ON = 2;
constexpr uint32_t DB_OFF = 1;
constexpr int32_t BLOCK_CUBE = 16;
constexpr uint32_t FP32_DATA_SIZE = 4;
constexpr int32_t FMAP_H_NUM = 2;
constexpr uint32_t BUFFER_NUM_DB = 2;
constexpr uint64_t TAIL_ROUND_HALF_DIVISOR = 2; // 尾轮核数分段阈值: 尾轮核数不超过总核数一半时放宽轮次

// DataCopyPad 硬件约束
// 详情见：https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/DataCopyPad_GMToL1.html
constexpr uint64_t MAX_DATA_COPY_BLOCK_COUNT = 4095;  // blockCount: 2^12 - 1
constexpr uint64_t MAX_DATA_COPY_BLOCK_LEN = 2097151; // blockLen(bytes): 2^21 - 1
constexpr uint64_t MAX_DATA_COPY_SRC_STRIDE = (1ULL << 40) - 1;

const size_t Y_INDEX = 0;
const size_t INPUT_SIZE_INDEX = 0;
const size_t FILTER_INDEX = 1;
const size_t OUTPUT_BP_INDEX = 2;
const size_t TRANSPOSE_X_INDEX = 1;
const size_t TRANSPOSE_FILTER_INDEX = 2;
const size_t BIAS_INDEX = 3;
const size_t SCALE0_INDEX = 4;
const size_t SCALE1_INDEX = 5; // MDC双输出场景下的第二个output对应的Scale1 input索引
const size_t ENABLE_HF32_INDEX = 5;
const size_t OUTPUT_PADDING_INDEX = 5;
const size_t OFFSET_X_INDEX = 6;
const size_t TRANSPOSE_ENABLE_HF32_INDEX = 7;
const size_t K_FUSION_MODE_CONV3D_TRANSPOSE_IDX = 7;
const size_t K_Y_QUANT_MODE_CONV3D_TRANSPOSE_IDX = 8;

const size_t FIXED_SHIFT_VAL_INDEX = 10;                   // MDC定点数量化fixedShiftVal Attr索引
const size_t DUAL_OUTPUT_EXTEND_CONV_TRANSPOSE_INDEX = 11; // MDC双输出场景标识符 Attr索引

struct DtypeFlags {
    bool hif8flag = false;
    bool fp8e4m3flag = false;
    bool bf16flag = false;
    bool f16flag = false;
    bool f32flag = false;
    bool int8flag = false;
    bool a16w8flag = false;
    bool f16int8flag = false;
};

constexpr int32_t NUM_THREE = 3;
constexpr uint32_t NUM_FIVE = 5;
constexpr uint32_t MAX_K_VALUE_SPLIT_K = 32768;
// 暂定切HkWk准入为8192
constexpr uint32_t MAX_K_VALUE_TILING_KERNEL = 8192;
constexpr uint32_t MAX_K_VALUE_FP32_DN = 2048;
// 基本块搜索与 kernel 拆分模式选择的代价模型使用的参数
constexpr uint64_t MTE2_ENGINE_BYTES_PER_CYCLE = 256;     // 每核 MTE2 带宽上限(字节/周期)
constexpr uint64_t L1_STRIDED_WRITE_BYTES_PER_CYCLE = 32; // C0 块跨步写入 L1 时的吞吐上限(字节/周期)
constexpr uint64_t UB_TO_L1_BYTES_PER_CYCLE = 128;        // UB 到 L1 连续写入时的吞吐上限(字节/周期)
constexpr uint64_t L0_LOAD_BYTES_PER_CYCLE_DEFAULT = 256; // L1 到 L0A/L0B 装载吞吐上限的默认值(字节/周期)
constexpr uint64_t K_ITER_MIN_CYCLES = 300; // 每个 K 分步时长的下限(周期): 分步内的指令下发与同步所需时间,
                                            // 矩阵乘短于它时分步时长由它决定
constexpr uint64_t K_ITER_ISSUE_CYCLES = 30; // 每条矩阵乘指令的下发开销(周期), 分步数越多累计越多
// 输出由向量核重排的耗时参数: 不经过 workspace 时结果从 UB 写回, 经过 workspace 时先从 workspace 读回
constexpr uint64_t KS_REARRANGE_FIXED_CYCLES = 1200; // 不经过 workspace 时每次重排的固定开销(周期)
constexpr uint64_t KS_REARRANGE_WRITE_BYTES_PER_CYCLE = 58; // 不经过 workspace 时 UB 到内存的有效速率(字节/周期)
constexpr uint64_t KSW_REARRANGE_FIXED_CYCLES = 3400; // 经过 workspace 时每次重排的固定开销(周期)
constexpr uint64_t KSW_READ_BYTES_PER_CYCLE = 45;     // workspace 到 UB 的有效速率(字节/周期)
constexpr uint64_t KSW_WRITE_BYTES_PER_CYCLE = 28;    // 经过 workspace 时 UB 到内存的有效速率(字节/周期)

// 按 HW 拆分时, H、W 单个方向最多划分的子核组数: 核不小于步长时为两组, 核小于步长时只有一组
constexpr uint32_t MAX_SUB_KERNEL_GROUPS_PER_AXIS = 2;

// tilingRunInfo_.tilingHkWkMode 取值
constexpr uint8_t NO_TILING_HWK = 0;
constexpr uint8_t TILING_HK = 1;
constexpr uint8_t TILING_HK_WK = 2;
// loadB1Condition_ 取值
constexpr uint8_t ENABLE_C04 = 1;
constexpr uint8_t ENABLE_TILING_HK = 2;
constexpr uint8_t ENABLE_TILING_HK_WK = 3;
constexpr uint8_t ENABLE_SMALL_KERNEL = 4;
constexpr uint8_t ENABLE_LOCAL_W = 5;

class Conv3DBackpropInputV2BaseTiling : public TilingBaseClass {
public:
    explicit Conv3DBackpropInputV2BaseTiling(gert::TilingContext* context) : TilingBaseClass(context) { Reset(); }
    ~Conv3DBackpropInputV2BaseTiling() override = default;
    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
        Reset();
    }

protected:
    // ============================== 一、框架流程(TilingBaseClass 接口的公共默认实现) ==============================
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override = 0;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;
    void Reset();

    // ============================== 二、形状/属性/数据类型解析 ==============================
    ge::graphStatus GetShapeAttrsInfoBase();
    ge::graphStatus GetPublicShapeAttrsInfo();
    ge::graphStatus SetCoreMemSizeInfo();
    bool GetShapeFormatInfo();
    void SetFuseTilingRunInfo();
    bool AnalyzeDtype() const;
    bool CheckDtypeFormatAttrs(size_t aMatrixesIndex, size_t bMatrixesIndex, bool hif8flag, bool fp8e4m3flag) const;
    bool IsLoadB1FractalZ() const;
    int32_t CalFmapH(const int32_t& mL1Size, bool isL1SplitHk = false) const;
    void SetGroupConvMode(optiling::Conv3DBackpropInputArch35TilingData& dxt);

    // ============================== 三、平台/SoC 查询与容量工具 ==============================
    bool IsSocVersion950() const;
    bool IsSocVersion960() const;
    uint64_t GetCVRation();
    bool CheckVectorCoreNum();
    size_t GetSysWorkspaceSize();
    uint32_t GetVectorScaleCount() const
    {
        const uint32_t scale0Count = runInfo_.quantMode0 == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ? 1U : 0U;
        const uint32_t scale1Count = runInfo_.quantMode1 == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ? 1U : 0U;
        return scale0Count + scale1Count;
    }
    bool CheckL0Size(uint32_t baseM, uint32_t baseN, uint32_t baseK, uint32_t l0Pbuffer = DB_ON);

    // ============================== 四、知识库(KB)回放 ==============================
    bool GetTilingFromRepo();
    // KB 回放后按当前场景修正条目未覆盖的场景契约字段（loadB1FractalZ、groupConvMode）。
    // 仅融合 SoC 生效；非融合版本维持原有回放口径（loadB1FractalZ 恒 0、enlarge 单独决定分组模式）。
    void ApplyRepoSceneContract();
    std::shared_ptr<tuningtiling::TuningTilingDef> GetKnowledgeTiling();
    bool GetTilingInputArgs(std::shared_ptr<void>& inputArgs, std::size_t& inputArgsSize);
    void TranslateRunInfoData();
    void TranslateTilingData(std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling);
    void TranslateTilingRunInfo(std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling);

    // ============================== 五、TilingData 字段设置 ==============================
    void SetRunInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt);
    void SetRunBaseShapeInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt);
    void SetBackpropPadInfo(optiling::Conv3DBackpropInputArch35TilingData& dxt);
    void SetCommonTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                             const L0TilingParams& l0Params);
    virtual void SetTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                               const L0TilingParams& l0Params);
    // 计算 enableDxPrefetch 位域。读取 tilingData_ 中已赋值的字段
    // (baseK/stepKb/pbuffer/singleCore* 等), 须在这些字段 set_ 之后调用。
    uint8_t CalcDxPrefetchFlags();

    // ============================== 六、L1 装载策略(stepKa/stepKb/双缓冲) ==============================
    virtual bool InitL1Params(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    bool UpdateIsBiasFullLoad(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    void AlignCout1(uint32_t& cout1A, uint32_t& cout1B, bool adaptFP32);
    void EqualL1MatchStepMNKCore(L1TilingParams& l1Params, const L0TilingParams& l0Params, uint64_t curHiWiSize,
                                 bool isNeedShrinkStepKa = false);
    virtual void EqualL1MatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    virtual void LadderMatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    void LadderMatchStepKWithFullLoad(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    virtual void CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params);

    // ============================== 七、L1 合法性校验与兜底 ==============================
    bool IsHkWkAligned(const L1TilingParams& l1Params, const L0TilingParams& l0Params);
    void CalcBL1Size(const L1TilingParams& l1Params, const L0TilingParams& l0Params, uint64_t& bL1Size);
    virtual bool IsL1ParamsValid(const L1TilingParams& l1Params, const L0TilingParams& l0Params);
    // 确保L1参数在合法范围内，并进行必要的调整以避免越界或资源超限
    virtual void LegalProtection(L1TilingParams& l1Params, L0TilingParams& l0Params);
    virtual bool ShrinkBaseMN(L1TilingParams& l1Params, L0TilingParams& l0Params);

    // ============================== 八、装载条件与前置转置判定 ==============================
    virtual void SetTilingCondition(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                    const L0TilingParams& l0Params);

    // ============================== 九、L0 基本块(baseM/baseN/baseK)策略 ==============================
    virtual void InitBaseMNK(L0TilingParams& l0Params);
    // 重新检查 L0 约束得到初始基本块, 并在满足启用条件时执行基本块搜索; 调用方负责准备搜索依赖的运行参数
    void AdjustBaseMNAndSearch(L0TilingParams& l0Params, uint32_t& baseM, uint32_t& baseN, uint32_t& baseK);
    // 计算按 HW 拆分时单个任务的输出经 workspace 重排时 AIV 读回的字节数, 不经 workspace 时为 0
    uint64_t CalcKernelSplitWorkspaceReadBytes(uint32_t baseM, uint32_t baseN) const;
    uint32_t CalculateOptimalBaseK(uint32_t baseM, uint32_t baseN, const L0TilingParams& l0Params,
                                   const TilingRunInfo& tilingRunInfo);
    void InitLocalWBaseMNK(L0TilingParams& l0Params);
    virtual void AdjustBaseMNK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo);
    void CloseL0PingPong(L0TilingParams& l0Params);
    virtual void UpdateL0CBufferMode(L0TilingParams& l0Params);
    virtual void OptimizeL0CBufferMode(CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                       L0TilingParams& l0Params);
    virtual void OptimizeL1BufferMode(const CoreTilingParams& coreParams, L1TilingParams& l1Params,
                                      const L0TilingParams& l0Params);

    // ============================== 十、核间切分 ==============================
    virtual void SetSingleCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params);
    void SetSingleCoreInfoCore(CoreTilingParams& coreParams, L0TilingParams& l0Params, uint64_t hwI, uint32_t kernelDHW,
                               uint64_t kSCnt);

    // ============================== 十一、切分准入判定(localW / balanceM 共用) ==============================
    static bool IsStrictOneDimShape(const Conv3dBpInputV2RunInfo& runInfo);
    static bool IsNcdhwOnly(const Conv3dBpInputV2RunInfo& runInfo);
    static bool IsExclusiveProviderActive(const TilingRunInfo& tilingRunInfo, uint8_t kernelSplitMode);
    uint64_t GetLocalWSplitL1Width(uint64_t baseM) const;
    bool IsLocalWWAxisBoundsValid() const;
    bool IsLocalWDepthwiseAdmitted() const;
    bool IsOneDimSplitInputAdmitted() const;
    bool IsLocalWGroupOneAdmitted() const;
    bool IsJointLocalWSplitCapable() const;

    // ============================== 十二、调试打印 ==============================
    void PrintRunInfoData();
    void PrintTilingRunInfo();
    void PrintTilingData();
    void PrintTilingSummary();
    bool PrintInputsAttrs(optiling::Conv3DBackpropInputArch35TilingData& tiling);
    void PrintOpAttrs(const std::string& opName, optiling::Conv3DBackpropInputArch35TilingData& tiling);

    // ============================== 成员变量(各模板共享) ==============================
    bool isGetTilingFromRepo = false;
    bool a1DbFlag_ = false;
    bool b1DbFlag_ = false;
    bool c0DbFlag_ = false;
    bool hasBiasFlag_ = false;
    bool hasDualOutput_ = false;
    uint8_t loadB2Condition_ = 0;
    uint8_t loadB1Condition_ = 0;
    uint8_t kernelSplitMode_ = 0;
    uint8_t groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    bool enableLocalWSplit_ = false;
    uint64_t localWSplitTileW_ = 0;
    int32_t coreNum_ = 1;
    int32_t isBiasFullLoad_ = 0;
    uint32_t singleIterateDk_ = 1;
    uint64_t usrSpaceSize = 0;

    int32_t blockSize_ = 16;
    uint32_t dtypeByteL0a_ = 2;
    uint32_t dtypeByteL0b_ = 2;
    uint32_t dtypeByteL0c_ = 4;
    const char* opName_ = "";
    optiling::OpTypeV2 opType_ = optiling::OpTypeV2::kConv3DBackpropInputV2;
    optiling::Conv3DBackpropInputArch35TilingData tilingData_ = {};
    Conv3dBpInputV2RunInfo runInfo_ = {};
    PlatformInfo platformInfo_;
    TilingRunInfo tilingRunInfo_;

private:
    // ---------- 二、形状/属性/数据类型解析(内部工具) ----------
    DtypeFlags ComputeDtypeFlags(const ge::DataType outputBackpropDtype, const ge::DataType filterDtype,
                                 const ge::DataType yDtype) const;
    bool AnalyzeFuseDtype(const DtypeFlags flags, const ge::DataType outputBackpropDtype,
                          const ge::DataType filterDtype, const ge::DataType yDtype) const;
    ge::graphStatus GetLargeHkWkTilingMode();
    bool CheckC04Enable();

    // ---------- 三、平台/SoC 查询与容量工具(内部工具) ----------
    bool NeedVectorCore();

    // ---------- 七、L1 合法性校验与兜底(内部工具) ----------
    bool ValidateLoadB1Copy(const L1TilingParams& l1Params, const L0TilingParams& l0Params,
                            uint64_t& bMatrixByteSize) const;
    bool ShrinkBaseK(L1TilingParams& l1Params, L0TilingParams& l0Params, const uint32_t maxBaseK);
    void ShrinkBasicBlock(L1TilingParams& l1Params, L0TilingParams& l0Params);

    // ---------- 八、装载条件与前置转置判定(内部工具) ----------
    uint32_t GetLoadB1Condition();
    uint32_t GetLoadB2Condition(const L1TilingParams& l1Params, const L0TilingParams& l0Params);
    uint32_t GetLoadB2ConditionByFormatAndKernel(const L0TilingParams& l0Params);
    bool CheckVecTrans16bitPlus(const CoreTilingParams& coreParams, const L0TilingParams& l0Params);
    bool CheckVecTransEnable(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                             const L0TilingParams& l0Params);
    bool CheckVecTransBoundary(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                               const L0TilingParams& l0Params) const;

    // ---------- 九、L0 基本块(baseM/baseN/baseK)策略(内部工具) ----------
    void AdjustBaseMWhenSmallN(uint32_t& baseM, uint32_t baseN, const L0TilingParams& l0Params,
                               const TilingRunInfo& tilingRunInfo);
    void AdjustBaseNWhenSmallM(uint32_t& baseN, uint32_t baseM, const L0TilingParams& l0Params,
                               const TilingRunInfo& tilingRunInfo);
    void AdjustBaseMNCommon(L0TilingParams& l0Params, const TilingRunInfo& tilingRunInfo, uint32_t& baseM,
                            uint32_t& baseN, uint32_t& baseK);
    void AdjustBaseKForSplitK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo);
    uint32_t CalculateMaxBaseM(uint32_t baseN, const L0TilingParams& l0Params);
    bool IsHugeMTinyNBaseMExpand(const L0TilingParams& l0Params) const;

    // ---------- SearchOptimalBaseMN 子函数 ----------
    struct CandidateScheme {
        uint32_t schemeM;
        uint32_t schemeN;
        uint64_t schemeTotalIter;
    };

    // 搜索上下文：缓存 SearchOptimalBaseMN 中用到的局部参数，避免在每个子函数中重复计算
    struct SearchMNContext {
        uint64_t hwI;
        uint64_t nVal;
        uint64_t batchDepth;
        uint64_t groupCnt;
        uint64_t dedxW;
        uint64_t splitWi;
        bool preferLargeM;
        // HBM 整芯片带宽(字节/周期)、每核 L2 带宽(字节/周期)、L2 容量
        double hbmTotalBytesPerCycle = 0;
        double l2BytesPerCyclePerCore = 0;
        uint64_t l2Size = 0;
        // L1 到 L0A、L0B 的装载吞吐上限(字节/周期), 两侧并行装载
        double l0aLoadBytesPerCycle = 0;
        double l0bLoadBytesPerCycle = 0;
        // 一个任务沿 N 方向的全部 K 长度: 不拆分与按 H 拆分为 kValue, 按 HW 拆分为各子核权重 tap 之和
        uint64_t kTotal = 0;
        // 按 HW 拆分时 H、W 两个方向各自的子核尺寸, 每个方向的组数不超过 MAX_SUB_KERNEL_GROUPS_PER_AXIS, 其余模式为 0
        uint64_t splitHk[MAX_SUB_KERNEL_GROUPS_PER_AXIS] = {0, 0};
        uint64_t splitWk[MAX_SUB_KERNEL_GROUPS_PER_AXIS] = {0, 0};
    };

    void SearchOptimalBaseMN(uint32_t& baseM, uint32_t& baseN, const L0TilingParams& l0Params);
    // 从平台信息读取 HBM/L2 带宽与 L2 容量, 写入搜索上下文
    void InitSearchMemBandwidth(SearchMNContext& ctx) const;
    // 计算候选方案每核的 MTE2 周期: 每类字节的有效速率取通路上各环节上限与来源带宽的最小值
    uint64_t CalcSearchMte2Cycles(const CandidateScheme& cand, const SearchMNContext& ctx, uint64_t aTaskBytes,
                                  uint64_t bTaskBytes) const;
    // 计算单个任务 (schemeM, schemeN) 从 GM 装入 L1 的 A、B 字节数
    void CalcSearchTaskBytes(const SearchMNContext& ctx, uint32_t schemeM, uint32_t schemeN, uint64_t& aTaskBytes,
                             uint64_t& bTaskBytes) const;
    // 计算按 HW 拆分时单个任务的 K 轴计算长度与 K 分步数: 各子核的 K 分别按 baseK 向上取整后求和
    uint64_t CalcSearchTaskKAxis(const SearchMNContext& ctx, uint32_t baseK, uint64_t& subKIterCnt) const;
    // 按 baseM、baseN 在 L0 容量上限内取存在合法 L1 装载方案的最大 baseK, 都不合法时返回 0
    uint32_t CalcMaxBaseKWithValidL1(const L0TilingParams& l0Params, uint32_t baseM, uint32_t baseN,
                                     uint32_t capacityBaseK);

    // 计算给定 (baseM, baseN) 下的总迭代次数，KernelSplit HW 模式下 singleCoreM 按 splitWi 对齐
    uint64_t CalcSearchTotalIter(const SearchMNContext& ctx, uint32_t tryM, uint32_t tryN) const;
    // 检查候选 (tryM, tryN) 是否满足 L0A/L0B/L0C 空间约束及 blockLimit 上限
    bool CheckSearchL0Constraint(const SearchMNContext& ctx, uint32_t tryM, uint32_t tryN, uint64_t blockLimit,
                                 const L0TilingParams& l0Params) const;
    // 判断候选方案 cand 是否优于当前最优方案 best
    // l0Params 用于按 L0A/L0B 容量推算最大 baseK，进而计算含 K 轴的 workload
    bool IsBetterSearchScheme(const CandidateScheme& cand, const CandidateScheme& best, const SearchMNContext& ctx,
                              const L0TilingParams& l0Params) const;
    // 计算 baseK：L0A/L0B 能装载的最大值（kValue 上限保护）
    uint32_t CalcMaxBaseK(uint32_t baseM, uint32_t baseN, const L0TilingParams& l0Params) const;
    // 在 blockLimit 约束下搜索最优 (baseM, baseN) 组合
    CandidateScheme DoSearchWithBlockLimit(const SearchMNContext& ctx, uint32_t baseM, uint32_t baseN,
                                           uint64_t blockLimit, const L0TilingParams& l0Params,
                                           uint64_t maxTasksPerCore = 0) const;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_TILING_BASE_H
