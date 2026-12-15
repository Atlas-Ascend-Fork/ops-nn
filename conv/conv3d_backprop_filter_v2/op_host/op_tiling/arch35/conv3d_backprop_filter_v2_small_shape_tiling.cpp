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
constexpr uint32_t NO_STREAMK_CALC = 0;
constexpr int32_t SMALL_SHAPE_STRIDE_HW_MAX = 2;
constexpr uint32_t SMALL_SHAPE_CORESTREAMK = 2;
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
    // 核内batchdout/hoOffset各只循环1次（无GM累加）且L0C累加精度在阈值内的充分条件
    uint64_t addAxisSize = static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * runInfo_.ho * runInfo_.wo;
    if (addAxisSize > SMALL_SHAPE_ADD_THRESHOLD) {
        OP_LOGD(opName_, "The batch*dout*ho*wo[%lu] > threshold[%lu] scenario cannot be admitted small shape tiling.",
                addAxisSize, SMALL_SHAPE_ADD_THRESHOLD);
        return false;
    }
    // 不触发splitW多轮搬入
    if (runInfo_.wo > SPLIT_WO_THRESHOLD) {
        OP_LOGD(opName_, "The wo[%d] > split wo threshold[%d] scenario cannot be admitted small shape tiling.",
                runInfo_.wo, SPLIT_WO_THRESHOLD);
        return false;
    }
    // kernel精简实现仅覆盖fp16/bf16与NCDHW（fp32/NDHWC/DHWCN回退streamk）
    if (dtypeByte_ != ge::GetSizeByDataType(ge::DT_BF16) && dtypeByte_ != ge::GetSizeByDataType(ge::DT_FLOAT16)) {
        OP_LOGD(opName_, "Small shape tiling only supports bf16/fp16, dtype size:%d, expected dtype size:%u or %u.",
                dtypeByte_, ge::GetSizeByDataType(ge::DT_BF16), ge::GetSizeByDataType(ge::DT_FLOAT16));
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
        OP_LOGD(opName_, "get tiling from knowledge_tiling success.");
        blockTiling_.coreNum = platformInfo_.core_num;
        PrintBasickBlockTilingData();
        isGetTilingFromRepo = true;
        return ge::GRAPH_SUCCESS;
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

    if ((blockTiling_.streamkType == NO_STREAMK_CALC) ||
        (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK == SMALL_SHAPE_CORESTREAMK)) {
        // 1、每核最多一个基本块、核内batchdout全量。
        // 2、streamkType=BATCHDOUT/HWOUT且coreStreamK==2:
        //    2个cube核按策略各算同一tile的一部分，块尾fixpipe到GM随路(atomic)累加（现路径）
        blockTiling_.coreBindDirection = TPL_SMALL_SHAPE;
        OP_LOGD(opName_,
                "SmallShape streamk tiling: streamkType[%u], coreStreamK[%u], singleCoreK[%lu], "
                "singleCoreBatchDout[%lu].",
                blockTiling_.streamkType, blockTiling_.coreStreamK, blockTiling_.singleCoreK,
                blockTiling_.singleCoreBatchDout);
    } else {
        OP_LOGD(
            opName_,
            "StreamkType is not NO_STREAMK_CALC or coreStreamK == 2 scenario cannot be admitted small shape tiling.");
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
    if (IsSocVersion960()) {
        workspaces[0] += WORKSIZE;
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropFilterV2", Conv3DBackpropFilterV2SmallShapeTiling, 7);

} // namespace Conv
} // namespace NN
} // namespace Ops
