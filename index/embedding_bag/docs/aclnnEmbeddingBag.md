# aclnnEmbeddingBag

## 产品支持情况

<!-- npu="960" id11 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id11 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

- 接口功能：根据indices从weight中获得一组被聚合的数，然后根据offsets的偏移和mode指定的聚合模式对获取的数进行max、sum、mean聚合。其余参数则更细化了计算过程的控制。
- shape推导公式：
  假设输入weight的shape为(numWeight, embeddingDim)，indices的shape为(bagIndices)，offsets的shape为(bagOffsets)。

  <!-- npu="A3,910b,910,310p" id7 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：

    - 当mode为sum模式：

    ```text
    output的shape为includeLastOffset ? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    offset2bag的shape为(bagIndices,)
    bagSize的shape为includeLastOffset ? (bagOffsets - 1) : (bagOffsets,)
    maxIndices的shape为includeLastOffset ? (bagOffsets - 1) : (bagOffsets,)
    ```

    - 当mode为mean模式：

    ```text
    output的shape为includeLastOffset? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    offset2bag的shape为(bagIndices,)
    bagSize的shape为includeLastOffset ? (bagOffsets - 1) : (bagOffsets,)
    maxIndices的shape为includeLastOffset ? (bagOffsets - 1) : (bagOffsets,)
    ```

    - 当mode为max模式：

    ```text
    output的shape为includeLastOffset ? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    offset2bag的shape为(bagIndices,)
    bagSize的shape为includeLastOffset ? (bagOffsets - 1) : (bagOffsets,)
    maxIndices的shape为includeLastOffset ? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    ```

  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT系列产品</term>：

    - 当mode为sum模式：

    ```text
    output的shape为includeLastOffset ? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    offset2bag的shape为(bagIndices,)
    bagSize的shape为(bagOffsets,)
    maxIndices的shape为(0,)
    ```

    - 当mode为mean模式：

    ```text
    output的shape为includeLastOffset? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    offset2bag的shape为(bagIndices,)
    bagSize的shape为(bagOffsets,)
    maxIndices的shape为(0,)
    ```

    - 当mode为max模式：

    ```text
    output的shape为includeLastOffset ? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    offset2bag的shape为(bagIndices,)
    bagSize的shape为(bagOffsets,)
    maxIndices的shape为includeLastOffset ? (bagOffsets - 1, embeddingDim) : (bagOffsets, embeddingDim)
    ```

  <!-- end id8 -->

<!-- npu="950" id12 -->
- 在<term>Ascend 950PR&950DT系列产品</term>上，当indices的shape为(numBags, bagLength)时，offsets可传nullptr，每行对应一个bag。此时output的shape为(numBags, embeddingDim)，offset2bag为(numBags * bagLength,)，bagSize为(numBags,)，max模式的maxIndices为(numBags, embeddingDim)，sum/mean模式为(0,)。省略offsets时，辅助输出的数据类型与indices一致，indices须为INT32或INT64；includeLastOffset不影响2D indices。当indices为1D时，必须提供offsets。
- <term>Ascend 950PR&950DT系列产品</term>的空Tensor约束：当weight、indices或1D indices使用的offsets为空Tensor时，仅支持output、offset2bag、bagSize和maxIndices均为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
<!-- end id12 -->

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnEmbeddingBagGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnEmbeddingBag”接口执行计算。

```cpp
aclnnStatus aclnnEmbeddingBagGetWorkspaceSize(
 const aclTensor* weight,
 const aclTensor* indices,
 const aclTensor* offsets,
 bool             scaleGradByFreq,
 int64_t          mode,
 bool             sparse,
 const aclTensor* perSampleWeights,
 bool             includeLastOffset,
 int64_t          paddingIdx,
 aclTensor*       output,
 aclTensor*       offset2bag,
 aclTensor*       bagSize,
 aclTensor*       maxIndices,
 uint64_t*        workspaceSize,
 aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnEmbeddingBag(
 void*            workspace,
 uint64_t         workspaceSize,
 aclOpExecutor*   executor,
 aclrtStream      stream)
```

## aclnnEmbeddingBagGetWorkspaceSize

- **参数说明**

    <table style="undefined;table-layout: fixed; width: 1391px"><colgroup>
    <col style="width: 177px">
    <col style="width: 120px">
    <col style="width: 273px">
    <col style="width: 274px">
    <col style="width: 172px">
    <col style="width: 116px">
    <col style="width: 114px">
    <col style="width: 145px">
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
        <td>weight</td>
        <td>输入</td>
        <td>词嵌入矩阵，包含所有词的嵌入向量。</td>
        <td>支持空Tensor。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>输入</td>
        <td>包含索引的张量，指定要从weight中提取哪些词的嵌入向量。</td>
        <td>取值范围为[0, weight.shape[0])，不支持负数和越界值。支持空Tensor。</td>
        <td>INT32、INT64、INT16、INT8、UINT8</td>
        <td>ND</td>
        <td>1-2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>offsets</td>
        <td>可选输入</td>
        <td>用于将indices分割成多个bag的偏移量张量。</td>
        <td>元素需按升序排列，且需满足：offsets[0]必须为0；offsets中每个元素均不大于indices的元素个数（当includeLastOffset为true时，最后一个元素为最后一个bag的结束边界）。支持空Tensor，但includeLastOffset为true时offsets不能为空Tensor，需至少包含最后一个边界元素。</td>
        <td>INT32、INT64、INT16、INT8、UINT8</td>
        <td>ND</td>
        <td>0-1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>scaleGradByFreq</td>
        <td>输入</td>
        <td>用于控制是否根据词频缩放梯度。</td>
        <td>当scaleGradByFreq为false时，不会根据词频对梯度进行缩放。当前版本仅支持false；传入true时接口不拦截，计算结果不保证。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>mode</td>
        <td>输入</td>
        <td>用于控制聚合模式。</td>
        <td>0表示sum聚合模式，1表示mean聚合模式，其他表示max聚合模式。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>sparse</td>
        <td>输入</td>
        <td>用于控制稀疏模式。</td>
        <td>当为false时，表示weight非稀疏矩阵。当前版本仅支持false；传入true时接口不拦截，计算结果不保证。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>perSampleWeights</td>
        <td>可选输入</td>
        <td>指定样本权重。</td>
        <td>nullptr表示不使用该参数；非nullptr时，数据类型需与weight一致，元素个数需与indices一致。各产品的维度和模式限制见表后说明。支持空Tensor，但需满足元素个数与indices一致；当perSampleWeights为空Tensor（元素个数为0）而indices非空时，返回ACLNN_ERR_PARAM_INVALID。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>1-2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>includeLastOffset</td>
        <td>输入</td>
        <td>控制是否包含最后的偏移。</td>
        <td><ul><li>当为false时，表示不包含最后的偏移。</li><li>当为true时，表示包含最后的偏移。</li><li>indices为2维时，includeLastOffset不生效，按false处理。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>paddingIdx</td>
        <td>输入</td>
        <td>指定不参与计算的索引值，indices中等于该值的元素不参与计算。默认值为-1，表示不指定这样的索引值。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>output</td>
        <td>输出</td>
        <td>词嵌入矩阵聚合后的结果。</td>
        <td>支持空Tensor。仅当weight、indices或1D indices使用的offsets为空Tensor时可为空Tensor。</td>
        <td>与weight一致</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>offset2bag</td>
        <td>输出</td>
        <td>记录每个输入索引所属的bag编号。</td>
        <td>offset2bag的shape按功能说明中的规则推导，数据类型由调用方在支持范围内指定。支持空Tensor，为空Tensor时不写出offset2bag结果。</td>
        <td>INT32、INT64</td>
        <td>ND</td>
        <td>0-1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bagSize</td>
        <td>输出</td>
        <td>每个bag的大小。</td>
        <td>bagSize的shape按功能说明中的规则推导，数据类型由调用方在支持范围内指定。支持空Tensor。仅当weight、indices或1D indices使用的offsets为空Tensor时可为空Tensor。</td>
        <td>INT32、INT64</td>
        <td>ND</td>
        <td>0-1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>maxIndices</td>
        <td>输出</td>
        <td>当mode为max时，记录每个bag中各嵌入分量的最大值对应的行索引。</td>
        <td>maxIndices的shape按功能说明中的规则推导，数据类型由调用方在支持范围内指定。支持空Tensor。</td>
        <td>INT32、INT64</td>
        <td>ND</td>
        <td>max模式为2维；sum、mean模式为1维。</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

  <!-- npu="A3,910b,910,310p" id9 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：indices仅支持0-1维，perSampleWeights仅支持1维且在除sum模式外的其他模式必须为nullptr。
  - indices和offsets的数据类型至少一个为INT32或INT64；当数据类型为INT16、INT8、UINT8时，接口内部会转换为INT32进行计算。

  <!-- end id9 -->
  <!-- npu="950" id10 -->
  - <term>Ascend 950PR&950DT系列产品</term>：indices支持1-2维，非nullptr的perSampleWeights支持1-2维。
  - <term>Ascend 950PR&950DT系列产品</term>：weight为空Tensor时，仅支持所有输出均为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  - <term>Ascend 950PR&950DT系列产品</term>：indices为空Tensor时，仅支持所有输出均为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  - <term>Ascend 950PR&950DT系列产品</term>：1D indices使用的offsets为空Tensor时，仅支持所有输出均为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  - <term>Ascend 950PR&950DT系列产品</term>：output仅在weight、indices或1D indices使用的offsets为空Tensor时可为空Tensor，此时需与其余输出同时为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  - <term>Ascend 950PR&950DT系列产品</term>：weight、indices或1D indices使用的offsets为空Tensor时，offset2bag也需为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  - <term>Ascend 950PR&950DT系列产品</term>：bagSize仅在weight、indices或1D indices使用的offsets为空Tensor时可为空Tensor，此时需与其余输出同时为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  - <term>Ascend 950PR&950DT系列产品</term>：sum、mean模式下maxIndices的shape固定为(0,)，即空Tensor；max模式下，仅当weight、indices或1D indices使用的offsets为空Tensor时可为空Tensor，此时需与其余输出同时为空Tensor，否则返回ACLNN_ERR_PARAM_INVALID。
  <!-- end id10 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
    <col style="width: 276px">
    <col style="width: 132px">
    <col style="width: 836px">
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
      <td>weight、indices、output、offset2bag、bagSize或maxIndices是空指针，或indices为1D时offsets是空指针，或workspaceSize、executor是空指针。</td>
      </tr>
      <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>weight数据类型不在支持范围内，weight维度不是2维。</td>
      </tr>
      <tr>
      <td>indices的数据类型或维度超出当前产品的支持范围。</td>
      </tr>
      <tr>
      <td>offsets的数据类型不在支持范围内，或维度超过1维。</td>
      </tr>
      <tr>
      <td>indices和offsets的数据类型都不是INT32或INT64。</td>
      </tr>
      <tr>
      <td>perSampleWeights非nullptr时，数据类型与weight不一致、维度超出当前产品的支持范围、元素个数与indices不同，或在当前产品不支持传入perSampleWeights的模式下传入该参数。</td>
      </tr>
      <tr>
      <td>output数据类型与weight不一致，shape与定义不符。</td>
      </tr>
      <tr>
      <td>offset2bag、bagSize、maxIndices数据类型和shape与推导得到的数据类型和shape不符。</td>
      </tr>
    </tbody>
    </table>
  <!-- npu="950" id13 -->
  Ascend 950PR&950DT系列产品：weight、indices或1D indices使用的offsets为空Tensor，但至少一个输出Tensor非空。
  <!-- end id13 -->

## aclnnEmbeddingBag

- **参数说明**

    <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
      <col style="width: 200px">
      <col style="width: 162px">
      <col style="width: 882px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnEmbeddingBagGetWorkspaceSize获取。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnEmbeddingBag默认确定性实现。

当前版本`sparse`与`scaleGradByFreq`仅支持`false`；传入`true`时接口不会拦截，计算结果不保证。

- indices中每个元素的取值必须满足0 <= indices[i] < weight.shape[0]。接口不检查indices的取值范围，调用方需保证取值合法，传入负数或越界值时行为未定义。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_embedding_bag.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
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
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1.（固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // 示例采用max聚合模式（mode=2），该模式下maxIndices的shape与output一致，
  // 在Ascend 950PR&950DT系列、Atlas A2/A3系列等产品上均可直接运行
  std::vector<int64_t> weightShape = {3, 3};
  std::vector<int64_t> indicesShape = {6};
  std::vector<int64_t> offsetsShape = {4};
  std::vector<int64_t> outputShape = {4, 3};
  std::vector<int64_t> offset2bagShape = {6};
  std::vector<int64_t> bagSizeShape = {4};
  std::vector<int64_t> maxIndicesShape = {4, 3};

  void* weightDeviceAddr = nullptr;
  void* indicesDeviceAddr = nullptr;
  void* offsetsDeviceAddr = nullptr;
  void* outputDeviceAddr = nullptr;
  void* offset2bagDeviceAddr = nullptr;
  void* bagSizeDeviceAddr = nullptr;
  void* maxIndicesDeviceAddr = nullptr;

  aclTensor* weight = nullptr;
  aclTensor* indices = nullptr;
  aclTensor* offsets = nullptr;
  aclTensor* output = nullptr;
  aclTensor* offset2bag = nullptr;
  aclTensor* bagSize = nullptr;
  aclTensor* maxIndices = nullptr;

  std::vector<float> weightHostData = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<int64_t> indicesHostData = {1, 2, 0, 2, 2, 1};
  std::vector<int64_t> offsetsHostData = {0, 2, 4, 5};
  std::vector<float> outputHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<int64_t> offset2bagHostData = {0, 0, 0, 0, 0, 0};
  std::vector<int64_t> bagSizeHostData = {0, 0, 0, 0};
  std::vector<int64_t> maxIndicesHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  //创建weight aclTensor
  ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //创建indices aclTensor
  ret = CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT64, &indices);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //创建offsets aclTensor
  ret = CreateAclTensor(offsetsHostData, offsetsShape, &offsetsDeviceAddr, aclDataType::ACL_INT64, &offsets);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //创建output aclTensor
  ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //创建offset2bag aclTensor
  ret = CreateAclTensor(offset2bagHostData, offset2bagShape, &offset2bagDeviceAddr, aclDataType::ACL_INT64, &offset2bag);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //创建bagSize aclTensor
  ret = CreateAclTensor(bagSizeHostData, bagSizeShape, &bagSizeDeviceAddr, aclDataType::ACL_INT64, &bagSize);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //创建maxIndices aclTensor
  ret = CreateAclTensor(maxIndicesHostData, maxIndicesShape, &maxIndicesDeviceAddr, aclDataType::ACL_INT64, &maxIndices);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  //非tensor参数
  bool scaleGradByFreq = false;
  int64_t mode = 2;
  bool sparse = false;
  bool includeLastOffset = false;
  int64_t paddingIdx = 1;

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnEmbeddingBag第一段接口，perSampleWeights传入nullptr表示不使用样本权重
  ret = aclnnEmbeddingBagGetWorkspaceSize(weight, indices, offsets, scaleGradByFreq, mode, sparse, nullptr,
            includeLastOffset, paddingIdx, output, offset2bag, bagSize, maxIndices, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnEmbeddingBagGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnEmbeddingBag第二段接口
  ret = aclnnEmbeddingBag(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnEmbeddingBag failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto outputSize = GetShapeSize(outputShape);
  std::vector<float> outputResultData(outputSize, 0);
  ret = aclrtMemcpy(outputResultData.data(), outputResultData.size() * sizeof(outputResultData[0]), outputDeviceAddr,
                    outputSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < outputSize; i++) {
    LOG_PRINT("outputResult[%ld] is: %f\n", i, outputResultData[i]);
  }

  auto offset2bagSize = GetShapeSize(offset2bagShape);
  std::vector<int64_t> offset2bagResultData(offset2bagSize, 0);
  ret = aclrtMemcpy(offset2bagResultData.data(), offset2bagResultData.size() * sizeof(offset2bagResultData[0]), offset2bagDeviceAddr,
                    offset2bagSize * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < offset2bagSize; i++) {
    LOG_PRINT("offset2bagResult[%ld] is: %ld\n", i, offset2bagResultData[i]);
  }

  auto bagSizeSize = GetShapeSize(bagSizeShape);
  std::vector<int64_t> bagSizeResultData(bagSizeSize, 0);
  ret = aclrtMemcpy(bagSizeResultData.data(), bagSizeResultData.size() * sizeof(bagSizeResultData[0]), bagSizeDeviceAddr,
                    bagSizeSize * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < bagSizeSize; i++) {
    LOG_PRINT("bagSizeResult[%ld] is: %ld\n", i, bagSizeResultData[i]);
  }

  auto maxIndicesSize = GetShapeSize(maxIndicesShape);
  std::vector<int64_t> maxIndicesResultData(maxIndicesSize, 0);
  ret = aclrtMemcpy(maxIndicesResultData.data(), maxIndicesResultData.size() * sizeof(maxIndicesResultData[0]), maxIndicesDeviceAddr,
                    maxIndicesSize * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < maxIndicesSize; i++) {
    LOG_PRINT("maxIndicesResult[%ld] is: %ld\n", i, maxIndicesResultData[i]);
  }

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(weight);
  aclDestroyTensor(indices);
  aclDestroyTensor(offsets);
  aclDestroyTensor(output);
  aclDestroyTensor(offset2bag);
  aclDestroyTensor(bagSize);
  aclDestroyTensor(maxIndices);

  // 7. 释放device资源,需要根据具体API的接口定义修改
  aclrtFree(weightDeviceAddr);
  aclrtFree(indicesDeviceAddr);
  aclrtFree(offsetsDeviceAddr);
  aclrtFree(outputDeviceAddr);
  aclrtFree(offset2bagDeviceAddr);
  aclrtFree(bagSizeDeviceAddr);
  aclrtFree(maxIndicesDeviceAddr);

  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
