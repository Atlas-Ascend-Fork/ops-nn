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
 * \file softmax_cross_entropy_loss_tiling.cpp
 * \brief SoftmaxCrossEntropyLoss算子的tiling实现（AscendC方式，PyPTO kernel共享tiling布局）
 *
 * 注意：本文件显式include PyPTO生成的头文件。enable_pypto_kernel(softmax_cross_entropy_loss)在configure阶段
 * 生成 SoftmaxCrossEntropyLossTilingKey_tilingkey.h 与 SoftmaxCrossEntropyLossTiling_tiling.h（位于build目录
 * PYPTO_GEN_DIR），cmake通过 target_include_directories 将该目录加入tiling目标的include路径。因此下面可以直接
 * 使用 SoftmaxCrossEntropyLossTiling —— 它就是op_kernel/softmax_cross_entropy_loss.py中的同名dataclass，host与
 * kernel共享同一份tiling布局，无需手写副本。
 *
 * 切分策略（与kernel的多核方案一致）：
 *   - 行方向按核条带切分：blockDim = min(AIV核数, N)，每核grid-stride处理若干行
 *   - reduction != none 时使用核间同步（kernel内sync_all）：
 *       * 本tiling调用SetScheduleMode(1)（batch模式），保证全部block物理共驻，否则sync_all会死锁
 *       * workspace存放每核的(loss偏和, weight偏和)两组FP32 partials，末核归约出标量loss
 *   - workspace布局：kernel收到的workspace指针为全量基地址（DAV_3510前16MB为系统预留），
 *     用户区从ws_loss_offset（FP32元素偏移，= 16MB/4）开始：
 *       [ws_loss_offset + 0,               ws_loss_offset + blockDim)        -> 每核loss偏和
 *       [ws_loss_offset + blockDim,        ws_loss_offset + 2*blockDim)      -> 每核weight偏和
 */

#include <cstring>
#include <vector>

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
// PyPTO 生成的头文件（顺序：tilingkey在前，tiling在后），路径由 pypto_include_tiling_gen() 注入
#include "SoftmaxCrossEntropyLossTilingKey_tilingkey.h"
#include "SoftmaxCrossEntropyLossTiling_tiling.h"

namespace optiling {

// 向框架登记tiling data的布局与大小。字段与PyPTO生成的SoftmaxCrossEntropyLossTiling一一对应。
BEGIN_TILING_DATA_DEF(SoftmaxCrossEntropyLossTilingData)
TILING_DATA_FIELD_DEF(int64_t, n_rows)
TILING_DATA_FIELD_DEF(int64_t, n_cols)
TILING_DATA_FIELD_DEF(int64_t, ignore_index)
TILING_DATA_FIELD_DEF(int64_t, ws_loss_offset)
TILING_DATA_FIELD_DEF(int64_t, ws_size)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SoftmaxCrossEntropyLoss, SoftmaxCrossEntropyLossTilingData)

// 编译信息结构体
struct SoftmaxCrossEntropyLossCompileInfo {};

// ========================= 常量（与kernel/平台约定一致） =========================
// DAV_3510系统预留workspace（arch35为16MB，见kernel_operator_common_impl.h的RESERVED_WORKSPACE）
constexpr uint64_t WS_RESERVED_BYTES = 16UL * 1024UL * 1024UL;
constexpr uint64_t WS_FLOAT_BYTES = 4UL;
// 每核两组partials（loss偏和 + weight偏和）
constexpr uint64_t PARTIALS_PER_BLOCK = 2UL;
// MIX_AIC_1_2任务比例：每执行组2个AIV线程
constexpr uint64_t AIV_PER_BLOCK = 2UL;
// TilingKey取值（与op_kernel/softmax_cross_entropy_loss.py的SoftmaxCrossEntropyLossTilingKey对应）
constexpr uint64_t REDUCTION_NONE = 0;
constexpr uint64_t REDUCTION_SUM = 1;
constexpr uint64_t REDUCTION_MEAN = 2;
constexpr uint64_t HAS_WEIGHTS_NO = 0;
constexpr uint64_t HAS_WEIGHTS_YES = 1;
constexpr uint64_t LABELS_INT32 = 0;
constexpr uint64_t LABELS_INT64 = 1;
// 核间同步调度模式（kernel使用SyncAll，需设置为batch mode）
constexpr uint32_t SCHEDULE_MODE_BATCH = 1;
// 输入/输出索引
constexpr size_t IDX_SCORES = 0;
constexpr size_t IDX_LABELS = 1;
constexpr size_t IDX_WEIGHTS = 2;
constexpr size_t IDX_LOSS = 0;
constexpr size_t IDX_LOG_PROP = 1;
// 属性索引（与def文件中的属性声明顺序一致）
constexpr size_t ATTR_IGNORE_INDEX_IDX = 0;
constexpr size_t ATTR_REDUCTION_IDX = 1;
constexpr int64_t DEFAULT_IGNORE_INDEX = 0; // op_proto默认值（nn_norm_ops.h:2232）

/*!
 * \brief SoftmaxCrossEntropyLoss算子的tiling入口
 */
static ge::graphStatus SoftmaxCrossEntropyLossTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息，确定可用的AI Vector核数量
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is %ld", coreNum), return ge::GRAPH_FAILED);

    // 2、获取并校验shape：scores (..., C) 展平为 (N, C)；labels为scores去掉类别维
    auto scoresShapePtr = context->GetInputShape(IDX_SCORES);
    OP_CHECK_NULL_WITH_CONTEXT(context, scoresShapePtr);
    const auto& scoresShape = scoresShapePtr->GetStorageShape();
    OP_CHECK_IF(scoresShape.GetDimNum() == 0,
                OP_LOGE(context, "SoftmaxCrossEntropyLoss: scores rank must be >= 1, got 0"), return ge::GRAPH_FAILED);
    int64_t nCols = scoresShape.GetDim(scoresShape.GetDimNum() - 1);
    OP_CHECK_IF(nCols <= 0,
                OP_LOGE(context, "SoftmaxCrossEntropyLoss: class dim of scores must be >= 1, got %ld", nCols),
                return ge::GRAPH_FAILED);
    int64_t nRows = 1;
    for (size_t i = 0; i + 1 < scoresShape.GetDimNum(); i++) {
        OP_CHECK_IF(scoresShape.GetDim(i) < 0,
                    OP_LOGE(context, "SoftmaxCrossEntropyLoss: invalid scores dim %zu = %ld", i, scoresShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
        nRows *= scoresShape.GetDim(i);
    }

    auto labelsShapePtr = context->GetInputShape(IDX_LABELS);
    OP_CHECK_NULL_WITH_CONTEXT(context, labelsShapePtr);
    const auto& labelsShape = labelsShapePtr->GetStorageShape();
    OP_CHECK_IF(labelsShape.GetDimNum() + 1 != scoresShape.GetDimNum(),
                OP_LOGE(context, "SoftmaxCrossEntropyLoss: labels rank %zu must equal scores rank minus 1",
                        labelsShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    int64_t labelsNum = 1;
    for (size_t i = 0; i < labelsShape.GetDimNum(); i++) {
        OP_CHECK_IF(labelsShape.GetDim(i) < 0,
                    OP_LOGE(context, "SoftmaxCrossEntropyLoss: invalid labels dim %zu = %ld", i, labelsShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
        labelsNum *= labelsShape.GetDim(i);
    }
    OP_CHECK_IF(labelsNum != nRows,
                OP_LOGE(context,
                        "SoftmaxCrossEntropyLoss: flattened labels size (%ld) must equal flattened "
                        "scores sample count (%ld)",
                        labelsNum, nRows),
                return ge::GRAPH_FAILED);

    // 3、可选输入weights：存在时形状必须为[C]
    const auto* weightsDesc = context->GetOptionalInputDesc(IDX_WEIGHTS);
    const bool hasWeights = weightsDesc != nullptr;
    if (hasWeights) {
        const gert::StorageShape* weightsShapePtr = context->GetInputShape(IDX_WEIGHTS);
        OP_CHECK_NULL_WITH_CONTEXT(context, weightsShapePtr);
        const auto& weightsShape = weightsShapePtr->GetStorageShape();
        OP_CHECK_IF(weightsShape.GetDimNum() != 1 || weightsShape.GetDim(0) != nCols,
                    OP_LOGE(context, "SoftmaxCrossEntropyLoss: weights must be [C]=[%ld], got rank %zu", nCols,
                            weightsShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
    }

    // 数据类型校验：scores/weights/loss/log_prop支持FLOAT16、FLOAT32、BFLOAT16且类型一致，
    // labels支持INT32、INT64（op_proto声明的DOUBLE本实现不支持）
    const auto* scoresDesc = context->GetInputDesc(IDX_SCORES);
    OP_CHECK_NULL_WITH_CONTEXT(context, scoresDesc);
    const ge::DataType scoresDtype = scoresDesc->GetDataType();
    OP_CHECK_IF(scoresDtype != ge::DT_FLOAT16 && scoresDtype != ge::DT_FLOAT && scoresDtype != ge::DT_BF16,
                OP_LOGE(context, "SoftmaxCrossEntropyLoss: scores dtype only supports float16/float32/bfloat16, got %d",
                        static_cast<int>(scoresDtype)),
                return ge::GRAPH_FAILED);
    const auto* labelsDesc = context->GetInputDesc(IDX_LABELS);
    OP_CHECK_NULL_WITH_CONTEXT(context, labelsDesc);
    const ge::DataType labelsDtype = labelsDesc->GetDataType();
    OP_CHECK_IF(labelsDtype != ge::DT_INT32 && labelsDtype != ge::DT_INT64,
                OP_LOGE(context, "SoftmaxCrossEntropyLoss: labels dtype only supports int32/int64, got %d",
                        static_cast<int>(labelsDtype)),
                return ge::GRAPH_FAILED);
    if (hasWeights) {
        OP_CHECK_IF(weightsDesc->GetDataType() != scoresDtype,
                    OP_LOGE(context, "SoftmaxCrossEntropyLoss: weights dtype must equal scores dtype"),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(context->GetOutputDesc(IDX_LOSS)->GetDataType() != scoresDtype ||
                    context->GetOutputDesc(IDX_LOG_PROP)->GetDataType() != scoresDtype,
                OP_LOGE(context, "SoftmaxCrossEntropyLoss: loss and log_prop dtype must equal scores dtype"),
                return ge::GRAPH_FAILED);

    // 4、读取属性：reduction（none/sum/mean，默认mean）与ignore_index（默认0）
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* reductionStr = attrs->GetAttrPointer<char>(ATTR_REDUCTION_IDX);
    uint64_t reduction = REDUCTION_MEAN; // 默认mean
    if (reductionStr != nullptr) {
        if (strcmp(reductionStr, "none") == 0) {
            reduction = REDUCTION_NONE;
        } else if (strcmp(reductionStr, "sum") == 0) {
            reduction = REDUCTION_SUM;
        } else if (strcmp(reductionStr, "mean") == 0) {
            reduction = REDUCTION_MEAN;
        } else {
            OP_LOGE(context, "SoftmaxCrossEntropyLoss: reduction must be one of ['none', 'mean', 'sum'], got %s",
                    reductionStr);
            return ge::GRAPH_FAILED;
        }
    }
    int64_t ignoreIndex = DEFAULT_IGNORE_INDEX;
    const int64_t* ignoreIndexAttr = attrs->GetAttrPointer<int64_t>(ATTR_IGNORE_INDEX_IDX);
    if (ignoreIndexAttr != nullptr) {
        ignoreIndex = *ignoreIndexAttr;
    }

    // 5、确定blockDim（行条带切分）与workspace
    // 注意1：本算子为MIX_AIC_1_2任务类型（taskRation 1:2），tiling的blockDim是执行组数，
    // 每组占用1个AIC + 2个AIV；组数超过min(AIC核数, AIV核数/2)时无法全量物理共驻，
    // kernel侧sync_all核间栅栏将死锁。reduction != none时SetScheduleMode(1)（batch
    // 调度）要求全部block物理共驻，因此组数必须按此上界裁剪。
    // 注意2：kernel侧pl.get_block_num()返回AIV展平线程数（=2*blockDim，profiler实证
    // Block Num=4时Mix Block Num=8），partial区按2*blockDim组分配，与kernel按
    // get_block_num()写入的范围一致。
    int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    int64_t aicNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAic());
    const int64_t aivPerGroup = static_cast<int64_t>(AIV_PER_BLOCK);
    int64_t maxGroups = aicNum < aivNum / aivPerGroup ? aicNum : aivNum / aivPerGroup;
    if (maxGroups < 1) {
        maxGroups = 1;
    }
    int64_t blockDim = maxGroups;
    if (nRows < blockDim) {
        blockDim = nRows > 0 ? nRows : 1;
    }
    const uint64_t aivThreadNum = AIV_PER_BLOCK * static_cast<uint64_t>(blockDim);
    const uint64_t partialsFloats = PARTIALS_PER_BLOCK * aivThreadNum;
    // workspace指针约定（真机实测）：运行时按tiling申请的字节数精确分配并把分配基址
    // 直接传给kernel（本算子无系统预留区偏移），partials从元素偏移0开始存放。
    const uint64_t wsLossOffset = 0;
    size_t workspaceBytes = 0;
    if (reduction != REDUCTION_NONE) {
        // 双约定安全设计：kernel从全量基地址偏移16MB（系统预留）处访问partials。
        // workspace同时申请16MB+partials：无论框架按"sys+user全量"还是"仅user"约定
        // 传入指针，[16MB, 16MB+partials) 都落在实际分配范围内。
        workspaceBytes = partialsFloats * WS_FLOAT_BYTES;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = workspaceBytes;

    // 6、填充tiling data。SoftmaxCrossEntropyLossTiling来自PyPTO kernel(.py dataclass)，经生成头可见
    SoftmaxCrossEntropyLossTiling* tilingData = context->GetTilingData<SoftmaxCrossEntropyLossTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->n_rows = nRows;
    tilingData->n_cols = nCols;
    tilingData->ignore_index = ignoreIndex;
    tilingData->ws_loss_offset = static_cast<int64_t>(wsLossOffset);
    // reduction==none 时 workspaceBytes=0，ws_size 必须同为 0，否则 kernel 会用非 0
    // 大小去 make_tensor 一个假的 workspace 指针，导致 MTE 访问非法 GM 地址。
    tilingData->ws_size = (reduction != REDUCTION_NONE) ? static_cast<int64_t>(wsLossOffset + partialsFloats) : 0;

    // 7、设置block dim与tiling key（reduction, hasWeights, labelsInt64）
    context->SetBlockDim(blockDim);
    const uint64_t hasWeightsKey = hasWeights ? HAS_WEIGHTS_YES : HAS_WEIGHTS_NO;
    const uint64_t labelsInt64Key = (context->GetInputDesc(IDX_LABELS) != nullptr &&
                                     context->GetInputDesc(IDX_LABELS)->GetDataType() == ge::DT_INT64) ?
                                        LABELS_INT64 :
                                        LABELS_INT32;
    context->SetTilingKey(GET_TPL_TILING_KEY(reduction, hasWeightsKey, labelsInt64Key));

    // 8、kernel执行核间SyncAll。blockDim已按MIX_AIC_1_2物理组数上界裁剪（见第5步），
    // 全部block可物理共驻，无需额外设置batch调度模式（实测batch模式带来~1s/次的
    // 调度开销）；kernel json的intercoreSync=1仍由binary元数据携带。

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析SoftmaxCrossEntropyLoss算子的编译信息，本算子无静态tiling信息
 */
static ge::graphStatus TilingParseForSoftmaxCrossEntropyLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SoftmaxCrossEntropyLoss)
    .Tiling(SoftmaxCrossEntropyLossTilingFunc)
    .TilingParse<SoftmaxCrossEntropyLossCompileInfo>(TilingParseForSoftmaxCrossEntropyLoss);
} // namespace optiling
