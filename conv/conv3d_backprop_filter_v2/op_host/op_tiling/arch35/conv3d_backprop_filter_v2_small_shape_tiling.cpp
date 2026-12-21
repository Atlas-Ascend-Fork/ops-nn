/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_small_shape_tiling.cpp
 * \brief 小shape模板tiling实现
 */
#include "conv3d_backprop_filter_v2_small_shape_tiling.h"

#include <util/math_util.h>
#include <log/log.h>
#include <graph/utils/type_utils.h>
#include "op_host/tiling_templates_registry.h"
#include "error_util.h"
#include "conv/conv3d_backprop_filter_v2/op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace {
constexpr uint64_t SMALL_SHAPE_ADD_THRESHOLD = 65536; // 与kernel侧SINGLE_BLOCK_ADD_THRESHOLD保持一致
constexpr int32_t SMALL_SHAPE_STRIDE_HW_MAX = 2;
constexpr uint32_t SMALL_SHAPE_CORESTREAMK = 2;
constexpr uint64_t WORKSPACE_PIECE_NUM = 2; // N>2切K确定性归约的workspace份数（对齐stream_k模板口径）
} // namespace

bool Conv3DBackpropFilterV2SmallShapeTiling::CheckSmallShapeAttrs() const
{
    if (runInfo_.groups != 1) {
        OP_LOGD(opName_, "The groups[%d] != 1 scenario cannot be admitted small shape tiling.", runInfo_.groups);
        return false;
    }
    // H/W向pad准入放宽至≤1：kernel B侧经load3d padList虚拟零行（左右=padL/padR、顶部按批钳位、
    // 底部=255兼容值）+ 钳位装载支持；D向pad保持为0（dinIdx=oIdx+dkIdx恒有效，无须跳过逻辑）
    if (runInfo_.pad_f != 0 || runInfo_.pad_b != 0 || runInfo_.pad_u > 1 || runInfo_.pad_d > 1 || runInfo_.pad_l > 1 ||
        runInfo_.pad_r > 1) {
        OP_LOGD(opName_,
                "The pad scenario cannot be admitted small shape tiling: pad_f[%d], pad_b[%d] must be 0, pad_u[%d], "
                "pad_d[%d], pad_l[%d], pad_r[%d] must be <= 1.",
                runInfo_.pad_f, runInfo_.pad_b, runInfo_.pad_u, runInfo_.pad_d, runInfo_.pad_l, runInfo_.pad_r);
        return false;
    }
    // H/W向stride准入放宽至≤2：kernel经load3d strideH/W硬件strided walk（与通用路径同机制），
    // B侧行跨度按stride折算（GetHiCal预算公式stride感知，L1校验自动成立）；D向stride保持为1
    if (runInfo_.stride_d != 1 || runInfo_.stride_h > SMALL_SHAPE_STRIDE_HW_MAX ||
        runInfo_.stride_w > SMALL_SHAPE_STRIDE_HW_MAX) {
        OP_LOGD(opName_,
                "The stride scenario cannot be admitted small shape tiling: stride_d[%d] must be 1, stride_h[%d], "
                "stride_w[%d] must be <= %d.",
                runInfo_.stride_d, runInfo_.stride_h, runInfo_.stride_w, SMALL_SHAPE_STRIDE_HW_MAX);
        return false;
    }
    if (runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1) {
        OP_LOGD(opName_,
                "The dilation scenario cannot be admitted small shape tiling: dilation_d[%d], dilation_h[%d], "
                "dilation_w[%d] must be 1.",
                runInfo_.dilation_d, runInfo_.dilation_h, runInfo_.dilation_w);
        return false;
    }
    // H向窗口整行退化排除：kh==1且有H向pad时首/末批窗口全落padding（实装行数为0），无法装载
    if (runInfo_.kh == 1 && (runInfo_.pad_u != 0 || runInfo_.pad_d != 0)) {
        OP_LOGD(opName_,
                "The kh[%d] == 1 with h pad scenario cannot be admitted small shape tiling: pad_u[%d], pad_d[%d] "
                "must be 0 when kh is 1.",
                runInfo_.kh, runInfo_.pad_u, runInfo_.pad_d);
        return false;
    }
    // 核内无GM累加，L0C累加精度门控按“每核累加量<=阈值”精确校验（DoOpTiling在DoStreamKTiling
    // 切分后执行）；此处仅按最优切分N=core_num做粗过滤，大K（如bd*howo=262144切N=64每核4096）
    // 不再整体拦截，由切K模板分满核承接
    uint64_t addAxisSize = static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * runInfo_.ho * runInfo_.wo;
    if (addAxisSize > static_cast<uint64_t>(platformInfo_.core_num) * SMALL_SHAPE_ADD_THRESHOLD) {
        OP_LOGD(opName_,
                "The batch*dout*ho*wo[%lu] > core_num*threshold scenario cannot be admitted small shape "
                "tiling.",
                addAxisSize);
        return false;
    }
    // 不触发splitW多轮搬入
    if (runInfo_.wo > SPLIT_WO_THRESHOLD) {
        OP_LOGD(opName_, "The wo[%d] > split wo threshold[%d] scenario cannot be admitted small shape tiling.",
                runInfo_.wo, SPLIT_WO_THRESHOLD);
        return false;
    }
    if (format_.fmapFormat != ge::FORMAT_NCDHW || format_.dedyFormat != ge::FORMAT_NCDHW ||
        format_.filterFormat != ge::FORMAT_NCDHW) {
        OP_LOGD(opName_,
                "Small shape tiling only supports NCDHW, x format:%s, out_backprop format:%s, filter format:%s.",
                ge::TypeUtils::FormatToSerialString(format_.fmapFormat).c_str(),
                ge::TypeUtils::FormatToSerialString(format_.dedyFormat).c_str(),
                ge::TypeUtils::FormatToSerialString(format_.filterFormat).c_str());
        return false;
    }
    return true;
}

bool Conv3DBackpropFilterV2SmallShapeTiling::CheckSmallShapeSize() const
{
    // 粗估：以基本块MN上限(256)计算的最小基本块数不超过核数，保证calRound_=1可达；精确校验在DoOpTiling
    uint64_t totalCntMin = Ops::Base::CeilDiv(mmInfo_.mValue, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) *
                           Ops::Base::CeilDiv(mmInfo_.nValue, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) *
                           runInfo_.kd * runInfo_.real_g;
    return totalCntMin <= platformInfo_.core_num;
}

bool Conv3DBackpropFilterV2SmallShapeTiling::IsCapable()
{
    if (!IsSocVersion960()) {
        return false;
    }
    if (!CheckSmallShapeAttrs()) {
        return false;
    }
    return CheckSmallShapeSize();
}

uint64_t Conv3DBackpropFilterV2SmallShapeTiling::CalTotalCnt() const
{
    uint64_t mCnt = Ops::Base::CeilDiv(mmInfo_.mValue, blockTiling_.singleCoreM);
    uint64_t nCnt = Ops::Base::CeilDiv(mmInfo_.nValue, blockTiling_.singleCoreN);
    return mCnt * nCnt * runInfo_.kd * runInfo_.real_g;
}

ge::graphStatus Conv3DBackpropFilterV2SmallShapeTiling::DoOpTiling()
{
    // 知识库优先（与stream_k模板一致）：命中后直接下发KB条目的tiling与kernel模板（coreBindDirection），
    // 避免小shape准入抢占后丢失知识库调优结果
    if (Conv3DDWV2BasicBlockTilingArch35::GetTilingFromRepo()) {
        // 小shape模板（cbd=TPL_SMALL_SHAPE）不支持fp32输入：老fp32放通口径时代产生的
        // cbd=TPL_SMALL_SHAPE条目若按条目下发将走小shape模板kernel的b16口径导致错值，
        // 该组合视为未命中回退常规准入
        // 通用切K条目的有效分核数N：与kernel侧CalStreamkCoreNum同一口径（HWOUT: Ceil(ho*wo/singleCoreK)；
        // BATCHDOUT: Ceil(batch*dout/singleCoreBatchDout)）。切分类型不符或切分参数为0的退化条目无有效
        // 切分（kernel侧N=1但K/bd段长为0、无计算），纯fp32+3x3（非hf32）为精度问题场景（与常规准入
        // coreStreamK>2路径同口径拦截），上述异常条目同样视为未命中回退常规准入
        uint64_t streamkCoreNum = 0;
        if (tilingData_.dwTiling.streamkType == STREAMK_HWOUT && tilingData_.dwTiling.singleCoreK != 0) {
            streamkCoreNum = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.ho) * runInfo_.wo,
                                                static_cast<uint64_t>(tilingData_.dwTiling.singleCoreK));
        } else if (tilingData_.dwTiling.streamkType == STREAMK_BATCHDOUT &&
                   tilingData_.dwTiling.singleCoreBatchDout != 0) {
            streamkCoreNum = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout,
                                                static_cast<uint64_t>(tilingData_.dwTiling.singleCoreBatchDout));
        }
        const bool isPureFp32With3x3 = dtypeByte_ == ge::GetSizeByDataType(ge::DT_FLOAT) && runInfo_.hf32Flag != 1 &&
                                       runInfo_.kh == 3 && runInfo_.kw == 3;
        if (blockTiling_.coreBindDirection == TPL_SMALL_SHAPE && dtypeByte_ == ge::GetSizeByDataType(ge::DT_FLOAT)) {
            OP_LOGD(opName_, "The KB entry(cbd=TPL_SMALL_SHAPE) with fp32 input is ignored for base kernel.");
        } else if (blockTiling_.coreBindDirection == TPL_SMALL_SHAPE_STREAMK &&
                   (streamkCoreNum == 0 || isPureFp32With3x3)) {
            OP_LOGD(opName_, "The invalid KB entry(cbd=TPL_SMALL_SHAPE_STREAMK) is ignored for streamk kernel.");
        } else if ((blockTiling_.coreBindDirection == TPL_SMALL_SHAPE ||
                    blockTiling_.coreBindDirection == TPL_SMALL_SHAPE_STREAMK) &&
                   (tilingData_.dwTiling.singleCoreM == 0 || tilingData_.dwTiling.singleCoreN == 0)) {
            // 小shape模板条目的singleCoreM/N是计算基本块数（启动核数）的除数，为0时无法计算
            OP_LOGD(opName_, "The KB entry(cbd[%u]) is ignored: singleCoreM[%u] or singleCoreN[%lu] is 0.",
                    blockTiling_.coreBindDirection, tilingData_.dwTiling.singleCoreM, tilingData_.dwTiling.singleCoreN);
        } else {
            OP_LOGD(opName_, "get tiling from knowledge_tiling success.");
            blockTiling_.coreNum = platformInfo_.core_num;
            // KB回填usedCoreNum（host用于SetBlockDim）：小shape模板blockDim必须等于
            // totalCnt(不切K)或分核数*totalCnt(切K)，缺省0会回退coreNum，多出的无活核导致新模板
            // kernel越界/同步失败；老条目(cbd=STREAM_K)不受影响，保持coreNum回退。translate只回填
            // dwt.*，blockTiling_.singleCoreM/N需先同步，CalTotalCnt才正确
            blockTiling_.singleCoreM = tilingData_.dwTiling.singleCoreM;
            blockTiling_.singleCoreN = tilingData_.dwTiling.singleCoreN;
            uint64_t requiredCoreNum = 0;
            if (blockTiling_.coreBindDirection == TPL_SMALL_SHAPE_STREAMK) {
                requiredCoreNum = streamkCoreNum * CalTotalCnt();
            } else if (blockTiling_.coreBindDirection == TPL_SMALL_SHAPE) {
                // 小shape模板kernel按streamkType运行期分派：切K时以block_idx/2定位基本块、block_idx%2选分段
                // （kSplit2Core），blockDim须为2*totalCnt，否则漏段漏块
                const uint64_t splitCoreNum = tilingData_.dwTiling.streamkType == NO_STREAMK_CALC ?
                                                  1 :
                                                  SMALL_SHAPE_CORESTREAMK;
                requiredCoreNum = splitCoreNum * CalTotalCnt();
            }
            // 所需核数超过coreNum的条目不截断blockDim下发：kernel按block_idx与分核数的映射各算一个
            // 基本块的一段，AIV归约固定累加全部分核的slot，截断会缺基本块/切分核（AIV归约读到未写入
            // 的slot）；该条目视为未命中回退常规准入（常规准入保证所需核数不超过coreNum）
            if (requiredCoreNum > platformInfo_.core_num) {
                OP_LOGD(opName_, "The KB entry(cbd[%u]) is ignored: required core num[%lu] exceeds core num[%u].",
                        blockTiling_.coreBindDirection, requiredCoreNum, platformInfo_.core_num);
            } else {
                blockTiling_.usedCoreNum = static_cast<uint32_t>(requiredCoreNum);
                OP_LOGD(opName_, "KB restore usedCoreNum[%u], singleCoreM[%lu], singleCoreN[%lu], cbd[%u].",
                        blockTiling_.usedCoreNum, blockTiling_.singleCoreM, blockTiling_.singleCoreN,
                        blockTiling_.coreBindDirection);
                PrintBasickBlockTilingData();
                isGetTilingFromRepo = true;
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // 按stream_k的tiling方式计算tilingdata，然后进一步限制small_shape准入
    InitSplitWOI();
    if (!MultiCoreSplitMN()) {
        return ge::GRAPH_PARAM_INVALID;
    }

    AdjustSmallCaseBaseBlock();
    DoStreamKTiling();

    // 1、通用tiling为满足L1/LOAD3D限制可能切kernel或切W，均破坏“每核单轮搬入”，回退streamk
    if (blockTiling_.isSplitKernelHW || blockTiling_.splitWo != runInfo_.wo) {
        OP_LOGD(opName_,
                "The split kernel[%u] or splitWo[%u] != wo[%u] scenario cannot be admitted small shape tiling.",
                blockTiling_.isSplitKernelHW, blockTiling_.splitWo, runInfo_.wo);
        return ge::GRAPH_PARAM_INVALID;
    }

    uint64_t totalCnt = CalTotalCnt();
    if (totalCnt > platformInfo_.core_num) {
        OP_LOGD(opName_, "The totalCnt[%lu] > core_num[%u] scenario cannot be admitted small shape tiling.", totalCnt,
                platformInfo_.core_num);
        return ge::GRAPH_PARAM_INVALID;
    }

    // kernel精简实现要求singleCoreN==baseN（核内无n子块迭代、fixpipe走Normal单路径）：
    // baseN须为hk*wk*16整倍，否则回退streamk
    if (blockTiling_.blockBaseN % (runInfo_.kh * runInfo_.kw * BLOCK_CUBE) != 0) {
        OP_LOGD(opName_, "The baseN[%u] %% 16khkw != 0 scenario cannot be admitted small shape tiling.",
                blockTiling_.blockBaseN);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 小shape专属取值：每核恰好一个基本块、核内batchdout全量。
    // 核间切K：复用DoStreamKTiling的分核结果——streamkType=STREAMK_BATCHDOUT/STREAMK_HWOUT且
    // coreStreamK>=2时准入（DoStreamkBy*已将coreStreamK收敛为有效分核数N）。N个cube核按
    // BATCHDOUT/HWOUT策略各算同一tile的一部分：
    //   N==2（既有路径）：coreBindDirection=TPL_SMALL_SHAPE，kernel按运行期streamkType切分，
    //            块尾直接fixpipe到GM随路(atomic)累加，无vector核间累加、无workspace；
    //   N>2（通用切K模板）：coreBindDirection=TPL_SMALL_SHAPE_STREAMK，N>=3各核落盘workspace本核
    //            slot，AIV按固定slot顺序归约出y（确定性，见small_shape模块），GetWorkspaceSize按N>2分配。
    // fp32/hf32（b32分形）仅N>2路径放通；纯fp32+3x3（kh=kw=3且非hf32）精度问题场景拦截
    // 回退winograd/stream_k，hf32（fp32输入+enable_hf32）不受限按SetHF32Mode承接
    // L0C累加精度精确门控（每核累加量<=阈值，粗过滤见CheckSmallShapeAttrs）：切K时每核只累加
    // 本核切分轴份额（HWOUT=bd*singleCoreK、BATCHDOUT=singleCoreBatchDout*ho*wo），大K切N分
    // 满核后每核份额<<全量（如262144切N=64每核4096）不再拦截；份额超阈值回退stream_k
    const uint64_t howo = static_cast<uint64_t>(runInfo_.ho) * runInfo_.wo;
    uint64_t perCoreAddAxis = static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * howo;
    if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK >= SMALL_SHAPE_CORESTREAMK) {
        perCoreAddAxis = (blockTiling_.streamkType == STREAMK_HWOUT) ?
                             static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * blockTiling_.singleCoreK :
                             blockTiling_.singleCoreBatchDout * howo;
    }
    if (perCoreAddAxis > SMALL_SHAPE_ADD_THRESHOLD) {
        OP_LOGD(opName_, "The perCoreAddAxis[%lu] > threshold[%lu] scenario cannot be admitted small shape tiling.",
                perCoreAddAxis, SMALL_SHAPE_ADD_THRESHOLD);
        return ge::GRAPH_PARAM_INVALID;
    }
    if (blockTiling_.streamkType == NO_STREAMK_CALC) {
        // 1、每核最多一个基本块、核内batchdout全量（小shape模板仅覆盖fp16/bf16，fp32回退stream_k）
        if (dtypeByte_ == ge::GetSizeByDataType(ge::DT_FLOAT)) {
            OP_LOGD(opName_, "The fp32 non-ksplit scenario cannot be admitted small shape tiling.");
            return ge::GRAPH_PARAM_INVALID;
        }
        blockTiling_.coreBindDirection = TPL_SMALL_SHAPE;
    } else if (blockTiling_.coreStreamK == SMALL_SHAPE_CORESTREAMK) {
        // 2、streamkType=BATCHDOUT/HWOUT且coreStreamK==2（既有N=2路径，小shape模板仅fp16/bf16）:
        //    2个cube核按策略各算同一tile的一部分，块尾fixpipe到GM随路(atomic)累加（现路径）
        if (dtypeByte_ == ge::GetSizeByDataType(ge::DT_FLOAT)) {
            OP_LOGD(opName_, "The fp32 coreStreamK==2 scenario cannot be admitted small shape tiling.");
            return ge::GRAPH_PARAM_INVALID;
        }
        blockTiling_.coreBindDirection = TPL_SMALL_SHAPE;
        OP_LOGD(opName_,
                "SmallShape streamk tiling: streamkType[%u], coreStreamK[%u], singleCoreK[%lu], "
                "singleCoreBatchDout[%lu].",
                blockTiling_.streamkType, blockTiling_.coreStreamK, blockTiling_.singleCoreK,
                blockTiling_.singleCoreBatchDout);
    } else if (blockTiling_.coreStreamK > SMALL_SHAPE_CORESTREAMK) {
        // 3、coreStreamK>2：通用核间切K模板（N个cube核，N<=2 atomic/N>=3 workspace确定性归约）
        if (dtypeByte_ == ge::GetSizeByDataType(ge::DT_FLOAT) && runInfo_.hf32Flag != 1 && runInfo_.kh == 3 &&
            runInfo_.kw == 3) {
            OP_LOGD(opName_, "The pure fp32 3x3 scenario cannot be admitted small shape streamk tiling.");
            return ge::GRAPH_PARAM_INVALID;
        }
        blockTiling_.coreBindDirection = TPL_SMALL_SHAPE_STREAMK;
        OP_LOGD(opName_,
                "SmallShape streamk tiling: streamkType[%u], coreStreamK[%u], singleCoreK[%lu], "
                "singleCoreBatchDout[%lu].",
                blockTiling_.streamkType, blockTiling_.coreStreamK, blockTiling_.singleCoreK,
                blockTiling_.singleCoreBatchDout);
    } else {
        OP_LOGD(opName_, "StreamkType is not NO_STREAMK_CALC and coreStreamK < 2 scenario cannot be admitted "
                         "small shape tiling.");
        return ge::GRAPH_PARAM_INVALID;
    }

    OP_LOGD(opName_,
            "SmallShape tiling: totalCnt[%lu], usedCoreNum[%u], singleCoreM[%lu], singleCoreN[%lu], "
            "singleCoreK[%lu], singleCoreBatchDout[%lu].",
            totalCnt, blockTiling_.usedCoreNum, blockTiling_.singleCoreM, blockTiling_.singleCoreN,
            blockTiling_.singleCoreK, blockTiling_.singleCoreBatchDout);
    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DBackpropFilterV2SmallShapeTiling::GetTilingKey() const
{
    // 统一下发TPL_SMALL_SHAPE，核间是否切K由tilingData的streamkType区分（kernel入口运行期分派）；
    // GetTilingKey晚于DoOpTiling执行，直接读coreBindDirection得到对应kernel模板
    const uint64_t tilingKey = GET_TPL_TILING_KEY(blockTiling_.coreBindDirection, blockTiling_.isSplitKernelHW,
                                                  blockTiling_.groupEnlarge, 0, 0);
    OP_LOGD(context_->GetNodeName(), "tilingKey is: [%lu], coreBindDirection is: [%u], use small shape tiling",
            tilingKey, blockTiling_.coreBindDirection);
    return tilingKey;
}

ge::graphStatus Conv3DBackpropFilterV2SmallShapeTiling::GetWorkspaceSize()
{
    // 知识库命中时KB条目可能走streamk核间累加路径
    if (isGetTilingFromRepo) {
        return Conv3DBackpropFilterV2StreamKTiling::GetWorkspaceSize();
    }

    // TPL_SMALL_SHAPE：无streamk尾轮/无确定性计算/无libapi预转置，workspace为0；
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = 0;
    // N>2切K：各核部分和落盘workspace+AIV固定顺序归约（逐位确定），对齐stream_k模板口径
    // （2*coreNum*l0c；实际kernel侧仅用blockDim个L0C/4大小的slot，余量为口径冗余）
    if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK > SMALL_SHAPE_CORESTREAMK) {
        // workspace按L0C大小分配，l0c_size为0（平台信息缺失）时会少分配，kernel落盘部分和将越界写
        OP_CHECK_IF(platformInfo_.l0c_size == 0, OP_LOGE(opName_, "l0c_size is 0, workspace cannot be calculated."),
                    return ge::GRAPH_FAILED);
        workspaces[0] += WORKSPACE_PIECE_NUM * blockTiling_.coreNum * platformInfo_.l0c_size;
    }
    if (IsSocVersion960()) {
        workspaces[0] += WORKSIZE;
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropFilterV2", Conv3DBackpropFilterV2SmallShapeTiling, 7);

} // namespace Conv
} // namespace NN
} // namespace Ops
