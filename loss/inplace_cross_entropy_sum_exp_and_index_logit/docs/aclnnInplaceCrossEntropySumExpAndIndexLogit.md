# aclnnInplaceCrossEntropySumExpAndIndexLogit

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- **接口功能**：本算子为vocab并行（Tensor Parallelism）场景下CrossEntropy本地计算段的融合算子（原地更新版）。对按vocab维切分后的TP rank本地logits，在`all_reduce(MAX)`之后、`predictedLogits` / `sumExpLogits`的`all_reduce(SUM)`之前，一次性完成logits平移（减全局最大值）、target越界mask判定、本地target offset计算、target对应logit的gather，以及`exp`与沿vocab维的本地求和。与[aclnnCrossEntropySumExpAndIndexLogit](../../cross_entropy_sum_exp_and_index_logit/docs/aclnnCrossEntropySumExpAndIndexLogit.md)的区别在于`exp_logits`不再作为独立输出返回，而是就地覆盖入参`vocabParallelLogits`，降低中间tensor materialization开销。面向超大词表大模型训练场景。

- **计算公式**：

  设当前rank本地vocab shard为`vocabParallelLogits`，全局最大logit为`globalLogitsMax`，vocab分片范围为`[vocabStartIndex, vocabEndIndex)`。对每个token `i`、每个本地vocab位置`j`：

  **1. target mask：**

  $$
  targetMask[i] = \begin{cases} 1, & target[i] < vocabStartIndex \text{ 或 } target[i] \geq vocabEndIndex \\ 0, & \text{otherwise} \end{cases}
  $$

  **2. 本地target offset：**

  $$
  targetOffset[i] = \begin{cases} 0, & targetMask[i] = 1 \\ target[i] - vocabStartIndex, & targetMask[i] = 0 \end{cases}
  $$

  **3. predicted logit gather（logits平移）：**

  $$
  predictedLogits[i] = \begin{cases} 0, & targetMask[i] = 1 \\ vocabParallelLogits[i, targetOffset[i]] - globalLogitsMax[i], & targetMask[i] = 0 \end{cases}
  $$

  **4. exp计算（原地写回vocabParallelLogits）：**

  $$
  vocabParallelLogits[i, j] \leftarrow \exp\big(vocabParallelLogits[i, j] - globalLogitsMax[i]\big)
  $$

  **5. 本地求和：**

  $$
  sumExpLogits[i] = \sum_{j=0}^{V\_local-1} vocabParallelLogits[i, j]
  $$

- **特殊处理说明**：中间计算强制使用FLOAT（`BFLOAT16`输入自动升精度），exp操作数已减去全局最大值以抑制上溢，下溢按FLOAT自然返回0。本算子不涉及除法，无需除零保护。`sumExpLogits`沿V_local维的累加在单核内完成（无跨核规约、无AtomicAdd），累加顺序固定，相同输入多次调用结果一致，为确定性实现。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnInplaceCrossEntropySumExpAndIndexLogit`接口执行计算。

```cpp
aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
  aclTensor       *vocabParallelLogits,
  const aclTensor *target,
  const aclTensor *globalLogitsMax,
  int64_t          vocabStartIndex,
  int64_t          vocabEndIndex,
  const aclTensor *predictedLogitsOut,
  const aclTensor *sumExpLogitsOut,
  const aclTensor *targetOffsetOut,
  const aclTensor *targetMaskOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogit(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
  <col style="width: 160px">
  <col style="width: 100px">
  <col style="width: 260px">
  <col style="width: 260px">
  <col style="width: 140px">
  <col style="width: 80px">
  <col style="width: 280px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>vocabParallelLogits (aclTensor*)</td>
      <td>输入/输出</td>
      <td>当前TP rank的本地vocab shard logits，公式中的vocabParallelLogits。调用后该Tensor被exp结果原地覆盖。</td>
      <td>不支持空Tensor。取值不支持±inf和nan。</td>
      <td>FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td><ul><li>仅支持2维 [N, V_local] 或3维 [S, B, V_local]。</li><li>shape[:-1] 需与target.shape完全一致。</li><li>最后一维V_local范围：[16, 200K]；BFLOAT16时需为16的倍数，FLOAT时需为8的倍数。</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>target (aclTensor*)</td>
      <td>输入</td>
      <td>全局vocab索引，公式中的target。</td>
      <td>不支持空Tensor。取值需为非负整数（算子不校验target取值，负值按越界处理，对应targetMaskOut为1）。</td>
      <td>INT32</td>
      <td>ND</td>
      <td><ul><li>shape与vocabParallelLogits.shape[:-1] 完全一致。</li><li>展平后N = prod(shape) 范围：[1, 32K]。</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalLogitsMax (aclTensor*)</td>
      <td>输入</td>
      <td>all_reduce(MAX) 后得到的全局最大logit，公式中的globalLogitsMax。</td>
      <td>不支持空Tensor。数据类型需与vocabParallelLogits一致。数值上需满足globalLogitsMax[i] >= max_j(vocabParallelLogits[i, j])。</td>
      <td>同vocabParallelLogits</td>
      <td>ND</td>
      <td>shape与target完全一致。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>vocabStartIndex (int64_t)</td>
      <td>输入</td>
      <td>当前rank vocab分片起始索引（全局），公式中的vocabStartIndex。</td>
      <td>需满足vocabEndIndex > vocabStartIndex，且vocabStartIndex大于等于0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>vocabEndIndex (int64_t)</td>
      <td>输入</td>
      <td>当前rank vocab分片结束索引（全局），公式中的vocabEndIndex。</td>
      <td>需满足vocabEndIndex - vocabStartIndex == vocabParallelLogits.size(-1)。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>predictedLogitsOut (aclTensor*)</td>
      <td>输出</td>
      <td>target对应的logit减去globalLogitsMax的结果，公式中的predictedLogits。</td>
      <td>shape同target；target不在当前rank分片内时对应位置为0。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>同target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sumExpLogitsOut (aclTensor*)</td>
      <td>输出</td>
      <td>本地exp(logits - globalLogitsMax) 沿最后一维的求和，公式中的sumExpLogits。</td>
      <td>shape同target。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>同target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>targetOffsetOut (aclTensor*)</td>
      <td>输出</td>
      <td>target - vocabStartIndex，公式中的targetOffset。</td>
      <td>shape同target；target不在当前rank分片内时置0。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>同target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>targetMaskOut (aclTensor*)</td>
      <td>输出</td>
      <td>vocab越界掩码，1表示target不在当前rank分片内、0表示在内，公式中的targetMask。</td>
      <td>shape同target。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>同target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 263px">
  <col style="width: 88px">
  <col style="width: 619px">
  </colgroup>
  <thead>
  <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
  </tr></thead>
  <tbody>
  <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>vocabParallelLogits、target、globalLogitsMax、predictedLogitsOut、sumExpLogitsOut、targetOffsetOut、targetMaskOut是空指针。</td>
  </tr>
  <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>vocabParallelLogits或globalLogitsMax的数据类型不在支持范围内（FLOAT / BFLOAT16），或两者数据类型不一致；target的数据类型不是INT32。</td>
  </tr>
  <tr>
      <td>predictedLogitsOut、sumExpLogitsOut、targetOffsetOut、targetMaskOut为非连续Tensor。</td>
  </tr>
  <tr>
      <td rowspan="11">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="11">561002</td>
      <td>vocabParallelLogits维度不是2或3。</td>
  </tr>
  <tr>
      <td>vocabParallelLogits.shape[:-1] 与target.shape不一致。</td>
  </tr>
  <tr>
      <td>globalLogitsMax.shape与target.shape不一致。</td>
  </tr>
  <tr>
      <td>vocabStartIndex小于0，或vocabEndIndex <= vocabStartIndex。</td>
  </tr>
  <tr>
      <td>vocabEndIndex - vocabStartIndex != vocabParallelLogits.size(-1)。</td>
  </tr>
  <tr>
      <td>V_local不满足对齐约束（BFLOAT16时非16的倍数，FLOAT时非8的倍数）。</td>
  </tr>
  <tr>
      <td>N不在 [1, 32K] 范围或V_local不在 [16, 200K] 范围。</td>
  </tr>
  <tr>
      <td>vocabParallelLogits、target或globalLogitsMax为空Tensor（任一维为0）。</td>
  </tr>
  <tr>
      <td>非连续vocabParallelLogits的末维stride不为1，或3维输入的S/B维不连续（stride[0] != B * stride[1]）。</td>
  </tr>
  <tr>
      <td>非连续vocabParallelLogits的行stride不满足dtype对齐约束（BFLOAT16需16的倍数，FLOAT需8的倍数），或行stride小于V_local。</td>
  </tr>
  <tr>
      <td>输出shape不一致：predictedLogitsOut、sumExpLogitsOut、targetOffsetOut、targetMaskOut的shape与target.shape不一致。</td>
  </tr>
  </tbody>
  </table>

## aclnnInplaceCrossEntropySumExpAndIndexLogit

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- **确定性计算**：
  aclnnInplaceCrossEntropySumExpAndIndexLogit默认确定性实现。

- **Batch一致性说明**：
  aclnnInplaceCrossEntropySumExpAndIndexLogit默认Batch一致性实现。

- **原地语义**：
  - `vocabParallelLogits`既是输入也是输出，调用后被exp(vocabParallelLogits - globalLogitsMax)原地覆盖。
  - 算子返回4个输出（predictedLogitsOut、sumExpLogitsOut、targetOffsetOut、targetMaskOut），不含exp_logits。
  - exp_logits通过调用后的`vocabParallelLogits`获取，dtype跟随输入。

- **输入shape限制**：
    - vocabParallelLogits仅支持2维 [N, V_local] 或3维 [S, B, V_local]。
    - vocabParallelLogits.shape[:-1] 与target.shape完全一致。
    - globalLogitsMax.shape与target.shape完全一致。
    - V_local对齐约束：BFLOAT16输入时V_local需为16的倍数，FLOAT输入时V_local需为8的倍数（保证UB 32字节对齐）。
    - N（prod(target.shape)）范围：[1, 32K]。
    - V_local范围：[16, 200K]。

- **非连续输入输出**：
    - vocabParallelLogits支持非连续输入，exp_logits支持非连续输出。
    - predictedLogitsOut、sumExpLogitsOut、targetOffsetOut、targetMaskOut必须为连续Tensor，否则返回ACLNN_ERR_PARAM_INVALID（161002）。
    - 非连续vocabParallelLogits的末维stride必须为1。
    - 3维输入时S/B维必须连续，即stride[0] == B * stride[1]。
    - 非连续vocabParallelLogits的行stride（stride[0] for 2D, stride[1] for 3D）必须 >= V_local，禁止行间重叠的as_strided视图。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

示例中N=4、V_local=16，`vocabStartIndex`为0，`vocabEndIndex`取`V_local`（即16），即vocab分片范围为[0, 16)。`target`的取值均落在该范围内，因此输出的`targetMaskOut`全为0。`globalLogitsMax`取各token在本地logits中的最大值{1.5, 2.5, 3.5, 4.5}，满足globalLogitsMax[i] >= max_j(vocabParallelLogits[i, j])的约束。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_inplace_cross_entropy_sum_exp_and_index_logit.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }
}

void PrintOutIntResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<int32_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
        strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. 固定写法，device/stream初始化, 参考acl API
    int32_t deviceId = 1;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口定义构造
    // 示例使用 2 维 shape：N=4, V_local=16（FLOAT 时 V_local 需为 8 的倍数）
    int64_t N = 4;
    int64_t vLocal = 16;
    int64_t vocabStart = 0;
    int64_t vocabEnd = vLocal;

    std::vector<int64_t> logitsShape = {N, vLocal};
    std::vector<int64_t> targetShape = {N};

    void* logitsDeviceAddr = nullptr;
    void* targetDeviceAddr = nullptr;
    void* maxDeviceAddr = nullptr;
    void* predictedDeviceAddr = nullptr;
    void* sumExpDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* maskDeviceAddr = nullptr;

    aclTensor* logitsTensor = nullptr;
    aclTensor* targetTensor = nullptr;
    aclTensor* maxTensor = nullptr;
    aclTensor* predictedTensor = nullptr;
    aclTensor* sumExpTensor = nullptr;
    aclTensor* offsetTensor = nullptr;
    aclTensor* maskTensor = nullptr;

    // 构造示例输入数据
    std::vector<float> logitsHostData(N * vLocal, 0);
    for (int64_t i = 0; i < N; i++) {
        for (int64_t j = 0; j < vLocal; j++) {
            logitsHostData[i * vLocal + j] = static_cast<float>(i) * 1.0f + static_cast<float>(j) * 0.1f;
        }
    }
    std::vector<int32_t> targetHostData = {2, 5, 10, 15};
    std::vector<float> maxHostData = {1.5f, 2.5f, 3.5f, 4.5f};
    std::vector<float> predictedHostData(N, 0);
    std::vector<float> sumExpHostData(N, 0);
    std::vector<int32_t> offsetHostData(N, 0);
    std::vector<int32_t> maskHostData(N, 0);

    ret = CreateAclTensor(logitsHostData, logitsShape, &logitsDeviceAddr,
        aclDataType::ACL_FLOAT, &logitsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr,
        aclDataType::ACL_INT32, &targetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maxHostData, targetShape, &maxDeviceAddr,
        aclDataType::ACL_FLOAT, &maxTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(predictedHostData, targetShape, &predictedDeviceAddr,
        aclDataType::ACL_FLOAT, &predictedTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumExpHostData, targetShape, &sumExpDeviceAddr,
        aclDataType::ACL_FLOAT, &sumExpTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, targetShape, &offsetDeviceAddr,
        aclDataType::ACL_INT32, &offsetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maskHostData, targetShape, &maskDeviceAddr,
        aclDataType::ACL_INT32, &maskTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用第一段接口
    // 原地版：vocabParallelLogits 既是输入也是输出（exp_logits 原地写回），返回 4 个输出
    ret = aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
        logitsTensor,
        targetTensor,
        maxTensor,
        vocabStart,
        vocabEnd,
        predictedTensor,
        sumExpTensor,
        offsetTensor,
        maskTensor,
        &workspaceSize,
        &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用第二段接口
    ret = aclnnInplaceCrossEntropySumExpAndIndexLogit(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnInplaceCrossEntropySumExpAndIndexLogit failed. ERROR: %d\n", ret);
        return ret);

    // 4. 固定写法，同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值
    // inplace 版返回 4 个输出（predicted, sum_exp, offset, mask）
    // exp_logits = 调用后的 logitsTensor（原地载体）
    LOG_PRINT("predictedLogits:\n");
    PrintOutResult(targetShape, &predictedDeviceAddr);
    LOG_PRINT("sumExpLogits:\n");
    PrintOutResult(targetShape, &sumExpDeviceAddr);
    LOG_PRINT("expLogits (in-place carrier = logits after call):\n");
    PrintOutResult(logitsShape, &logitsDeviceAddr);
    LOG_PRINT("targetOffset:\n");
    PrintOutIntResult(targetShape, &offsetDeviceAddr);
    LOG_PRINT("targetMask:\n");
    PrintOutIntResult(targetShape, &maskDeviceAddr);

    // 6. 释放aclTensor
    aclDestroyTensor(logitsTensor);
    aclDestroyTensor(targetTensor);
    aclDestroyTensor(maxTensor);
    aclDestroyTensor(predictedTensor);
    aclDestroyTensor(sumExpTensor);
    aclDestroyTensor(offsetTensor);
    aclDestroyTensor(maskTensor);

    // 7. 释放device资源
    aclrtFree(logitsDeviceAddr);
    aclrtFree(targetDeviceAddr);
    aclrtFree(maxDeviceAddr);
    aclrtFree(predictedDeviceAddr);
    aclrtFree(sumExpDeviceAddr);
    aclrtFree(offsetDeviceAddr);
    aclrtFree(maskDeviceAddr);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
